# image_server/server.py
# Copyright (c) 2025, Unitree Robotics
# License: Apache-2.0
"""
A ZMQ-based image server that reads multi-image data from shared memory and publishes it.

Unchanged behavior for RGB:
- Reads concatenated triptych from MultiImageReader
- Encodes ENTIRE concatenated image as single-part JPEG
- Sends single-part binary (exactly as before)

Added behavior for DEPTH (front only, optional if SHM producer is present):
- Reads depth from FrontDepthReader
- Publishes multipart message on topic b"front_cam":
    [topic, json header, raw depth bytes]
  header example: {"type":"depth","encoding":"32FC1","width":640,"height":480}
"""

import cv2
import zmq
import time
import threading
import json
import numpy as np

from image_server.shared_memory_utils import MultiImageReader, FrontDepthReader


class ImageServer:
    def __init__(self, fps=30, port=5555, Unit_Test=False):
        """
        Multi-image server - read multi-image data from shared memory and publish it
        (RGB path unchanged; depth is optional)
        """
        print("[Image Server] Initializing multi-image server from shared memory")
        
        self.fps = fps
        self.port = port
        self.Unit_Test = Unit_Test
        self.running = False
        self.publish_thread = None
        self.frame_count = 0

        # Initialize multi-image shared memory reader (RGB triptych)
        self.multi_image_reader = MultiImageReader()

        # Initialize optional front-depth reader (new)
        try:
            self.front_depth_reader = FrontDepthReader()
            self._depth_enabled = True
        except Exception as e:
            print(f"[Image Server] Depth reader init failed (depth disabled): {e}")
            self.front_depth_reader = None
            self._depth_enabled = False

        # Set ZeroMQ context and socket
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(f"tcp://*:{self.port}")

        if self.Unit_Test:
            self._init_performance_metrics()

        print(f"[Image Server] Multi-image server initialized on port {self.port}")
        
        # start the publishing thread
        self.start_publishing()

    def _init_performance_metrics(self):
        self.frame_count = 0
        self.time_window = 1.0
        self.frame_times = []
        self.start_time = time.time()

    def _update_performance_metrics(self, current_time):
        self.frame_times.append(current_time)
        # Remove timestamps outside the time window
        self.frame_times = [t for t in self.frame_times if t >= current_time - self.time_window]
        self.frame_count += 1

    def _print_performance_metrics(self, current_time):
        if self.frame_count % 30 == 0:
            elapsed_time = current_time - self.start_time
            real_time_fps = len(self.frame_times) / self.time_window if self.frame_times else 0
            print(f"[Image Server] Real-time FPS: {real_time_fps:.2f}, Total frames sent: {self.frame_count}, Elapsed time: {elapsed_time:.2f} sec")

    # -------- NEW: depth sender (does not affect RGB path) --------
    def _send_front_depth_if_available(self):
        """Publish front depth as multipart (topic, header JSON, raw payload) if available."""
        if not getattr(self, "_depth_enabled", False) or self.front_depth_reader is None:
            return
        d = self.front_depth_reader.read()
        if d is None:
            return
        # d is HxW np.uint16 (16UC1) or np.float32 (32FC1)
        h, w = d.shape
        enc = "16UC1" if d.dtype == np.uint16 else "32FC1"
        header = {
            "type": "depth",
            "encoding": enc,
            "width": int(w),
            "height": int(h),
        }
        # topic must be front_cam so the bridge maps it to /front_cam/depth
        self.socket.send_multipart([
            b"front_cam",
            json.dumps(header).encode("utf-8"),
            memoryview(d.tobytes()),
        ])

    def send_process(self):
        """Read the concatenated images from shared memory and send them (RGB unchanged)."""
        print("[Image Server] Starting send_process from shared memory...")
        
        try:
            period = 1.0 / float(self.fps) if self.fps and self.fps > 0 else 0.0
            while True:
                loop_start = time.time()

                # ---- RGB (UNCHANGED): single-part JPEG of the full concatenated image ----
                concatenated_image = self.multi_image_reader.read_concatenated_image()
                if concatenated_image is None:
                    # if there is no image data, wait a moment and try again
                    time.sleep(0.01)
                else:
                    # encode the images
                    ret, buffer = cv2.imencode('.jpg', concatenated_image)
                    if ret:
                        jpg_bytes = buffer.tobytes()
                        # send the message (single part, unchanged)
                        self.socket.send(jpg_bytes)
                        self.frame_count += 1
                    else:
                        print("[Image Server] Frame imencode is failed.")

                # ---- DEPTH (NEW): independent of RGB, multipart with header on topic 'front_cam' ----
                self._send_front_depth_if_available()

                # optional fps pacing (kept consistent with old code intent)
                if period > 0.0:
                    dt = time.time() - loop_start
                    sleep_rem = period - dt
                    if sleep_rem > 0:
                        time.sleep(sleep_rem)

        except KeyboardInterrupt:
            print("[Image Server] Interrupted by user.")
        finally:
            cv2.destroyAllWindows()  # close the display window
            self._close()

    def start_publishing(self):
        """Start the publishing thread"""
        if not self.running:
            self.running = True
            self.publish_thread = threading.Thread(target=self.send_process)
            self.publish_thread.daemon = True
            self.publish_thread.start()
            print("[Image Server] Multi-image publishing thread started")

    def stop_publishing(self):
        """Stop the publishing thread"""
        if self.running:
            self.running = False
            if self.publish_thread:
                self.publish_thread.join(timeout=1.0)
            print("[Image Server] Publishing thread stopped")

    def _close(self):
        """Close the server"""
        self.stop_publishing()
        cv2.destroyAllWindows()
        
        # close the shared memory readers
        if hasattr(self, 'multi_image_reader'):
            try:
                self.multi_image_reader.close()
            except Exception:
                pass

        if hasattr(self, 'front_depth_reader') and self.front_depth_reader is not None:
            try:
                self.front_depth_reader.close()
            except Exception:
                pass
            
        # close the network connection
        try:
            self.socket.close()
        except Exception:
            pass
        try:
            self.context.term()
        except Exception:
            pass
        print("[Image Server] Multi-image server closed")

    def __del__(self):
        """Destructor"""
        self._close()


if __name__ == "__main__":
    # keep the same entry behavior
    server = ImageServer(fps=30, Unit_Test=False)
    server.send_process()
