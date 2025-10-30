#!/usr/bin/env python3
"""
Multi-Camera Motion Detection with ROI and Webhook Alerts
Supports webcam and RTSP feeds with polygon ROIs, motion detection, recording, and webhook notifications.
"""

import cv2
import numpy as np
import threading
import json
import time
import os
import queue
import argparse
import sys
from datetime import datetime
from typing import Dict, List, Tuple
import tkinter as tk
from tkinter import ttk
import requests
from dataclasses import dataclass
import logging
import signal

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("MotionDetectionApp")

# Data structure for ROI
@dataclass
class ROI:
    name: str
    polygon: List[Tuple[int, int]]  # List of (x,y) tuples

# Data structure for camera configuration
@dataclass
class CameraConfig:
    id: str
    source: int or str  # webcam index or RTSP URL
    resolution: Tuple[int, int]
    fps: int
    roi_file: str
    motion_threshold: int
    min_contour_area: int

class WebhookManager:
    """Manages webhook notifications"""
    
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
        self.queue = queue.Queue()
        self.session = requests.Session()
        
    def send_alert(self, camera_id: str, event_type: str, 
                   roi_name: str = "", snapshot_path: str = None,
                   timestamp: str = None):
        """Queue an alert to be sent asynchronously"""
        payload = {
            "camera_id": camera_id,
            "event_type": event_type,
            "roi_name": roi_name,
            "timestamp": timestamp or datetime.now().isoformat(),
            "snapshot": None
        }
        
        if snapshot_path and os.path.exists(snapshot_path):
            try:
                with open(snapshot_path, 'rb') as f:
                    img_data = base64.b64encode(f.read()).decode('utf-8')
                payload["snapshot"] = img_data
            except Exception as e:
                logger.error(f"Error encoding snapshot: {e}")
        
        self.queue.put(payload)
        
    def start_sending(self):
        """Start a background thread to send webhooks"""
        def process_queue():
            while True:
                try:
                    payload = self.queue.get(timeout=1)
                    if payload is None:  # Shutdown signal
                        break
                    
                    try:
                        response = self.session.post(
                            self.webhook_url,
                            json=payload,
                            timeout=5
                        )
                        if response.status_code not in (200, 201):
                            logger.error(f"Webhook failed with status {response.status_code}: {response.text}")
                    except Exception as e:
                        logger.error(f"Error sending webhook: {e}")
                    
                    self.queue.task_done()
                except queue.Empty:
                    continue
        
        self.thread = threading.Thread(target=process_queue, daemon=True)
        self.thread.start()
        
    def stop(self):
        """Stop the webhook sending thread"""
        self.queue.put(None)
        if self.thread.is_alive():
            self.thread.join(timeout=2)

class ROIManager:
    """Manages ROI loading, saving, and interactive editing"""
    
    def __init__(self):
        self.rois: Dict[str, List[ROI]] = {}
        self.current_roi: List[ROI] = []
        
    def load_roi(self, file_path: str) -> List[ROI]:
        """Load ROI from JSON file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            self.current_roi = [
                ROI(roi["name"], roi["polygon"]) 
                for roi in data.get("rois", [])
            ]
            return self.current_roi
        except Exception as e:
            logger.error(f"Error loading ROI: {e}")
            return []
            
    def save_roi(self, file_path: str):
        """Save ROI to JSON file"""
        data = {
            "camera_id": os.path.basename(file_path).split('.')[0],
            "timestamp": datetime.now().isoformat(),
            "rois": [
                {
                    "name": roi.name,
                    "polygon": roi.polygon
                }
                for roi in self.current_roi
            ]
        }
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            logger.error(f"Error saving ROI: {e}")
            
    def interactive_roi_selection(self, window_name: str = "ROI Selection"):
        """Interactive polygon ROI selection using mouse input"""
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._draw_polygon)
        self.current_roi = []
        self.drawing = False
        self.current_polygon = []
        self.roi_complete = False
        
        # Instruction text
        font = cv2.FONT_HERSHEY_SIMPLEX
        instructions = "Instructions: Click to add points, Press 'c' to complete ROI, 'q' to quit"
        
        while not self.roi_complete:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c') and len(self.current_polygon) > 2:
                # Complete current polygon
                self.current_roi.append(ROI(f"ROI {len(self.current_roi)+1}", self.current_polygon.copy()))
                self.current_polygon = []
                
                # Ask if want to add more ROIs
                add_more = input("Add another ROI? (y/n): ").lower() == 'y'
                if not add_more:
                    self.roi_complete = True
                    
            elif key == ord('q'):
                self.roi_complete = True
                
        cv2.destroyAllWindows()
        return self.current_roi
        
    def _draw_polygon(self, event, x, y, flags, param):
        """Mouse callback for polygon drawing"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.current_polygon.append((x, y))
            
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.drawing and len(self.current_polygon) > 0:
                # Right-click to remove last point
                self.current_polygon.pop()
                
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            # Update display with temporary line to mouse position
            temp_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.polylines(temp_img, [np.array(self.current_polygon)], isClosed=False, color=(0, 0, 255), thickness=2)
            
            if len(self.current_polygon) > 0:
                cv2.line(temp_img, self.current_polygon[-1], (x, y), (0, 255, 0), 1)
                
            cv2.imshow("ROI Selection", temp_img)

class CameraManager:
    """Manages camera connection, frame capture, and recording"""
    
    def __init__(self, config: CameraConfig, roi_manager: ROIManager, 
                 webhook_manager: WebhookManager, motion_detector, 
                 output_dir: str = "recordings"):
        self.config = config
        self.roi_manager = roi_manager
        self.webhook = webhook_manager
        self.motion_detector = motion_detector
        self.output_dir = output_dir
        self.lock = threading.Lock()
        
        # Create directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs("snapshots", exist_ok=True)
        
        # Load ROI
        self.rois = roi_manager.load_roi(config.roi_file)
        if not self.rois:
            logger.info(f"No ROI found for {config.id}, starting interactive selection...")
            self.rois = roi_manager.interactive_roi_selection()
            roi_manager.save_roi(config.roi_file)
            
        self.running = False
        self.cap = None
        self.thread = None
        self.is_recording = False
        self.record_start_time = None
        self.writer = None
        
        # Motion state tracking
        self.last_motion_time = 0
        self.motion_active = False
        
        # FPS calculation
        self.frame_count = 0
        self.fps = 0.0
        self.last_time = time.time()
        
    def start(self):
        """Start the camera processing thread"""
        if not self.cap or not self.cap.isOpened():
            self._init_camera()
            
        self.running = True
        self.thread = threading.Thread(target=self._process, daemon=True)
        self.thread.start()
        
    def stop(self):
        """Stop the camera processing thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
            
        if self.cap:
            self.cap.release()
            
        if self.writer:
            self.writer.release()
            
        cv2.destroyAllWindows()
            
    def _init_camera(self):
        """Initialize camera connection with retry logic"""
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                self.cap = cv2.VideoCapture(self.config.source)
                if not self.cap.isOpened():
                    raise Exception(f"Camera {self.config.id} not accessible")
                    
                # Set properties
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution[1])
                self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)
                
                # Read first frame to verify
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    raise Exception(f"No frame from camera {self.config.id}")
                    
                logger.info(f"Camera {self.config.id} initialized successfully")
                return
                
            except Exception as e:
                logger.error(f"Camera init attempt {attempt+1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                else:
                    raise e
                    
    def _process(self):
        """Main processing loop"""
        while self.running:
            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    logger.warning(f"Lost frame from camera {self.config.id}, attempting reconnection...")
                    self._init_camera()
                    time.sleep(2)
                    continue
                    
                # FPS calculation
                self.frame_count += 1
                current_time = time.time()
                elapsed = current_time - self.last_time
                if elapsed >= 1.0:
                    self.fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.last_time = current_time
                    
                # Process frame for each ROI
                for roi in self.rois:
                    self._process_roi(frame, roi)
                    
                # Show preview
                preview_frame = self._add_overlay(frame.copy())
                cv2.imshow(f"{self.config.id} - Press 'q' to quit", preview_frame)
                
                # Exit on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
            except Exception as e:
                logger.error(f"Processing error for camera {self.config.id}: {e}")
                time.sleep(1)
                
    def _process_roi(self, frame: np.ndarray, roi: ROI):
        """Process motion detection for a specific ROI"""
        # Extract ROI polygon
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        pts = np.array(roi.polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        
        # Apply motion detection
        motion_detected = self.motion_detector.detect(frame, mask, self.config.motion_threshold, self.config.min_contour_area)
        
        current_time = time.time()
        
        if motion_detected:
            # Record start time of motion
            self.last_motion_time = current_time
            
            # Start recording if not already
            if not self.is_recording:
                self._start_recording()
                
                # Send webhook alert
                snapshot_path = self._save_snapshot(frame)
                self.webhook.send_alert(
                    self.config.id,
                    "motion_start",
                    roi.name,
                    snapshot_path
                )
                
        else:
            # If motion stopped for this ROI
            if self.is_recording and (current_time - self.last_motion_time) > 1.0:
                # Stop recording
                self._stop_recording()
                
                # Send webhook alert
                snapshot_path = self._save_snapshot(frame)
                self.webhook.send_alert(
                    self.config.id,
                    "motion_end",
                    roi.name,
                    snapshot_path
                )
                
    def _start_recording(self):
        """Start recording video clip"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.config.id}_motion_{timestamp}.mp4"
        filepath = os.path.join(self.output_dir, filename)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(filepath, fourcc, 20.0, self.config.resolution)
        self.record_start_time = time.time()
        self.is_recording = True
        
        logger.info(f"Started recording for {self.config.id}")
        
    def _stop_recording(self):
        """Stop recording video clip"""
        if self.writer:
            self.writer.release()
            self.writer = None
            
        duration = time.time() - self.record_start_time
        self.is_recording = False
        
        logger.info(f"Stopped recording for {self.config.id}, duration: {duration:.1f}s")
        
    def _save_snapshot(self, frame: np.ndarray) -> str:
        """Save a snapshot of the current frame"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.config.id}_snapshot_{timestamp}.jpg"
        filepath = os.path.join("snapshots", filename)
        
        cv2.imwrite(filepath, frame)
        return filepath
        
    def _add_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Add UI overlays to frame"""
        # Add ROI polygons
        for roi in self.rois:
            pts = np.array(roi.polygon, dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(frame, roi.name, (pts[0][0], pts[0][1]-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add status indicator
        status = "Recording" if self.is_recording else "Monitoring"
        color = (0, 0, 255) if self.is_recording else (0, 255, 0)
        
        cv2.putText(frame, status, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Add FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame

class MotionDetector:
    """Optimized motion detection using temporal frame differencing"""
    
    def __init__(self, scale_factor: float = 0.5):
        self.scale_factor = scale_factor
        self.prev_frame = None
        self.lock = threading.Lock()
        
    def detect(self, frame: np.ndarray, mask: np.ndarray, 
              diff_threshold: int = 25, min_area: int = 500) -> bool:
        """Detect motion in ROI"""
        with self.lock:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, None, fx=self.scale_factor, fy=self.scale_factor)
            
            # Convert to grayscale
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            
            # Resize mask to match small_frame
            small_mask = cv2.resize(mask, (small_frame.shape[1], small_frame.shape[0]))
            
            # First frame - initialize
            if self.prev_frame is None:
                self.prev_frame = gray.copy()
                return False
                
            # Calculate frame difference
            frame_diff = cv2.absdiff(self.prev_frame, gray)
            
            # Apply Gaussian blur to smooth noise
            frame_diff = cv2.GaussianBlur(frame_diff, (5, 5), 0)
            
            # Apply threshold
            _, thresh = cv2.threshold(frame_diff, diff_threshold, 255, cv2.THRESH_BINARY)
            
            # Combine with mask to isolate ROI
            roi_diff = cv2.bitwise_and(thresh, small_mask)
            
            # Find contours
            contours, _ = cv2.findContours(roi_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Check if any contour is above threshold
            scale_factor_inv = 1.0 / self.scale_factor
            for contour in contours:
                # Scale contour area back to original resolution
                area = cv2.contourArea(contour) * scale_factor_inv * scale_factor_inv
                if area > min_area:
                    self.prev_frame = gray.copy()
                    return True
                    
            # Update previous frame
            self.prev_frame = gray.copy()
            return False

class AppGUI:
    """Tkinter GUI for managing cameras and viewing feeds"""
    
    def __init__(self, master, camera_manager: CameraManager):
        self.master = master
        self.camera_manager = camera_manager
        self.roi_manager = ROIManager()
        self.webhook = WebhookManager("https://example.com/webhook")  # Dummy URL
        self.webhook.start_sending()
        
        self.master.title("Multi-Camera Motion Detection System")
        self.master.geometry("800x600")
        
        # Create notebook tabs
        self.notebook = ttk.Notebook(master)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create camera control panel
        self.create_camera_tab()
        
        # Create ROI management tab
        self.create_roi_tab()
        
        # Start the camera
        self.camera_manager.start()
        self.update_display()
        
        # Handle window close
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)
        
    def create_camera_tab(self):
        """Create the camera control tab"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Camera Control")
        
        # Camera info
        info_frame = ttk.LabelFrame(frame, text="Camera Information")
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(info_frame, text=f"ID: {self.camera_manager.config.id}").pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Source: {self.camera_manager.config.source}").pack(anchor=tk.W)
        ttk.Label(info_frame, text=f"Resolution: {self.camera_manager.config.resolution}").pack(anchor=tk.W)
        
        # Control buttons
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(btn_frame, text="Save Snapshot", command=self.save_snapshot).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Load New ROI", command=self.load_new_roi).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Start Recording", command=self.start_recording).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Stop Recording", command=self.stop_recording).pack(side=tk.LEFT, padx=5)
        
        # Live view
        view_frame = ttk.LabelFrame(frame, text="Live View")
        view_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas = tk.Canvas(view_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Status label
        self.status_label = ttk.Label(frame, text="Status: Initializing...")
        self.status_label.pack(anchor=tk.W, padx=5, pady=5)
        
    def create_roi_tab(self):
        """Create the ROI management tab"""
        roi_frame = ttk.Frame(self.notebook)
        self.notebook.add(roi_frame, text="ROI Management")
        
        # ROI list
        list_frame = ttk.LabelFrame(roi_frame, text="Current ROIs")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.roi_listbox = tk.Listbox(list_frame)
        self.roi_listbox.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # ROI controls
        controls_frame = ttk.Frame(roi_frame)
        controls_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(controls_frame, text="Add New ROI", command=self.add_new_roi).pack(side=tk.LEFT, padx=5)
        ttk.Button(controls_frame, text="Delete Selected ROI", command=self.delete_roi).pack(side=tk.LEFT, padx=5)
        ttk.Button(controls_frame, text="Save ROI", command=self.save_roi).pack(side=tk.LEFT, padx=5)
        
        # Update ROI list
        self.update_roi_list()
        
    def update_display(self):
        """Update the GUI display"""
        # Get the latest frame from camera
        ret, frame = self.camera_manager.cap.read()
        if ret:
            # Resize frame to fit canvas
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                h, w = frame.shape[:2]
                aspect = w / h
                
                if w > h:
                    new_w = canvas_width
                    new_h = int(canvas_width / aspect)
                else:
                    new_h = canvas_height
                    new_w = int(canvas_height * aspect)
                    
                # Resize and display frame
                frame = cv2.resize(frame, (new_w, new_h))
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Update canvas
                self.photo = tk.PhotoImage(data=cv2.imencode(".ppm", frame_rgb)[1].tobytes())
                self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
                
                # Update status
                status = "Recording" if self.camera_manager.is_recording else "Monitoring"
                self.status_label.config(text=f"Status: {status} | FPS: {self.camera_manager.fps:.1f}")
                
        # Schedule next update
        self.master.after(30, self.update_display)  # ~30 FPS update rate
        
    def update_roi_list(self):
        """Update the ROI listbox"""
        self.roi_listbox.delete(0, tk.END)
        for roi in self.camera_manager.rois:
            self.roi_listbox.insert(tk.END, f"{roi.name} - {len(roi.polygon)} points")
            
    def save_snapshot(self):
        """Save a snapshot of current frame"""
        ret, frame = self.camera_manager.cap.read()
        if ret:
            self.camera_manager._save_snapshot(frame)
            self.status_label.config(text="Status: Snapshot saved")
            
    def load_new_roi(self):
        """Load new ROI configuration"""
        self.camera_manager.rois = self.roi_manager.interactive_roi_selection()
        self.roi_manager.save_roi(self.camera_manager.config.roi_file)
        self.update_roi_list()
        self.status_label.config(text="Status: ROI updated")
        
    def start_recording(self):
        """Manually start recording"""
        if not self.camera_manager.is_recording:
            self.camera_manager._start_recording()
            self.status_label.config(text="Status: Manual recording started")
            
    def stop_recording(self):
        """Manually stop recording"""
        if self.camera_manager.is_recording:
            self.camera_manager._stop_recording()
            self.status_label.config(text="Status: Manual recording stopped")
            
    def add_new_roi(self):
        """Add a new ROI"""
        # Switch to camera tab to allow ROI selection
        self.notebook.select(0)
        
        # Trigger ROI selection
        new_roi = self.roi_manager.interactive_roi_selection()
        if new_roi:
            self.camera_manager.rois.extend(new_roi)
            self.roi_manager.save_roi(self.camera_manager.config.roi_file)
            self.update_roi_list()
            
    def delete_roi(self):
        """Delete selected ROI"""
        selection = self.roi_listbox.curselection()
        if selection:
            index = selection[0]
            del self.camera_manager.rois[index]
            self.update_roi_list()
            
    def save_roi(self):
        """Save current ROI configuration"""
        self.roi_manager.save_roi(self.camera_manager.config.roi_file)
        self.status_label.config(text="Status: ROI saved")
        
    def on_close(self):
        """Handle window close event"""
        self.camera_manager.stop()
        self.webhook.stop()
        self.master.destroy()

def create_default_config(config_file: str = "config.json"):
    """Create a default configuration file"""
    default_config = {
        "cameras": [
            {
                "id": "cam1",
                "source": 0,
                "resolution": [1280, 720],
                "fps": 30,
                "roi_file": "roi_cam1.json",
                "motion_threshold": 25,
                "min_contour_area": 500
            },
            {
                "id": "cam2",
                "source": "rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101",
                "resolution": [1920, 1080],
                "fps": 30,
                "roi_file": "roi_cam2.json",
                "motion_threshold": 25,
                "min_contour_area": 500
            }
        ],
        "webhook_url": "https://your-webhook-endpoint.com/motion",
        "output_dir": "recordings",
        "snapshot_dir": "snapshots"
    }
    
    with open(config_file, 'w') as f:
        json.dump(default_config, f, indent=4)
        
    print(f"Created default config file: {config_file}")
    print("Please update with your camera settings and webhook URL.")

def load_config(config_file: str) -> Dict:
    """Load configuration from JSON file"""
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        sys.exit(1)

def signal_handler(signum, frame):
    """Handle termination signal"""
    logger.info("Termination signal received, shutting down...")
    sys.exit(0)

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Multi-Camera Motion Detection with ROI and Webhook Alerts")
    parser.add_argument("--config", default="config.json", help="Path to configuration file")
    parser.add_argument("--camera-id", help="Specific camera ID to run (default: all)")
    parser.add_argument("--gui", action="store_true", help="Launch GUI mode")
    parser.add_argument("--create-config", action="store_true", help="Create default config file and exit")
    
    args = parser.parse_args()
    
    # Set up signal handling
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Create default config if requested
    if args.create_config:
        create_default_config(args.config)
        sys.exit(0)
        
    # Load configuration
    config = load_config(args.config)
    
    # Initialize webhook manager
    webhook_url = config.get("webhook_url", "https://your-webhook-endpoint.com/motion")
    webhook_manager = WebhookManager(webhook_url)
    webhook_manager.start_sending()
    
    # Initialize ROI manager
    roi_manager = ROIManager()
    
    # Create directories
    os.makedirs(config.get("output_dir", "recordings"), exist_ok=True)
    os.makedirs(config.get("snapshot_dir", "snapshots"), exist_ok=True)
    
    # Initialize camera managers
    camera_managers = []
    for cam_config_data in config["cameras"]:
        # Filter by camera ID if specified
        if args.camera_id and cam_config_data["id"] != args.camera_id:
            continue
            
        cam_config = CameraConfig(
            id=cam_config_data["id"],
            source=cam_config_data["source"],
            resolution=tuple(cam_config_data["resolution"]),
            fps=cam_config_data["fps"],
            roi_file=cam_config_data["roi_file"],
            motion_threshold=cam_config_data.get("motion_threshold", 25),
            min_contour_area=cam_config_data.get("min_contour_area", 500)
        )
        
        # Initialize motion detector
        motion_detector = MotionDetector(scale_factor=0.5)
        
        # Initialize camera manager
        cam_manager = CameraManager(
            config=cam_config,
            roi_manager=roi_manager,
            webhook_manager=webhook_manager,
            motion_detector=motion_detector,
            output_dir=config.get("output_dir", "recordings")
        )
        
        camera_managers.append(cam_manager)
        
    if not camera_managers:
        logger.error("No cameras found in configuration")
        sys.exit(1)
        
    try:
        if args.gui:
            # Launch GUI mode
            root = tk.Tk()
            # For simplicity, we'll start with the first camera in GUI
            app = AppGUI(root, camera_managers[0])
            root.mainloop()
        else:
            # CLI mode - run all cameras
            for cam_manager in camera_managers:
                cam_manager.start()
                
            # Keep main thread alive
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("Shutting down...")
                
    finally:
        # Clean up
        webhook_manager.stop()
        for cam_manager in camera_managers:
            cam_manager.stop()
        cv2.destroyAllWindows()
        logger.info("Application terminated successfully")

if __name__ == "__main__":
    main()