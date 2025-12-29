#!/usr/bin/env python3
"""
RTSP Stream Checker for Seeed Studio Camera on Jetson Nano
Uses OpenCV to connect and display RTSP stream
"""

import cv2
import argparse
import sys
import time

def check_rtsp_stream(rtsp_url, show_stream=True, save_frame=False):
    """
    Check RTSP stream connection and display video
    
    Args:
        rtsp_url: RTSP stream URL
        show_stream: Whether to display the stream
        save_frame: Whether to save a test frame
    """
    print("=" * 60)
    print("RTSP Stream Checker - Seeed Studio Camera")
    print("=" * 60)
    print(f"Connecting to: {rtsp_url}")
    print("Press 'q' to quit, 's' to save frame")
    print("=" * 60)
    
    # Open RTSP stream
    cap = cv2.VideoCapture(rtsp_url)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open RTSP stream: {rtsp_url}")
        print("\nTroubleshooting:")
        print("1. Check camera is connected and powered")
        print("2. Verify RTSP URL is correct")
        print("3. Check network connection")
        print("4. Try different RTSP URL format")
        return False
    
    print("✅ RTSP stream opened successfully!")
    print("\nStream Info:")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print()
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  Warning: Failed to read frame")
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Calculate FPS
            elapsed = time.time() - start_time
            if elapsed > 0:
                current_fps = frame_count / elapsed
            
            # Add info overlay
            info_text = f"Frame: {frame_count} | FPS: {current_fps:.1f}"
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            if show_stream:
                cv2.imshow('RTSP Stream - Seeed Studio Camera', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nStream stopped by user")
                break
            elif key == ord('s'):
                filename = f"rtsp_frame_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"✅ Frame saved: {filename}")
            elif key == ord('i'):
                # Print frame info
                print(f"\nFrame Info:")
                print(f"  Size: {frame.shape}")
                print(f"  Type: {frame.dtype}")
                print(f"  Total frames received: {frame_count}")
            
    except KeyboardInterrupt:
        print("\n\nStream interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cap.release()
        if show_stream:
            cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\nStream Statistics:")
        print(f"  Total frames: {frame_count}")
        print(f"  Duration: {elapsed:.2f} seconds")
        print(f"  Average FPS: {avg_fps:.2f}")
        print("=" * 60)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Check RTSP stream from Seeed Studio Camera')
    parser.add_argument('--url', type=str, 
                       default='rtsp://admin:admin@192.168.1.100:554/stream1',
                       help='RTSP stream URL (default: rtsp://admin:admin@192.168.1.100:554/stream1)')
    parser.add_argument('--ip', type=str, 
                       help='Camera IP address (will construct RTSP URL)')
    parser.add_argument('--port', type=int, default=554,
                       help='RTSP port (default: 554)')
    parser.add_argument('--stream', type=str, default='stream1',
                       help='Stream name (default: stream1)')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display video (just test connection)')
    parser.add_argument('--save-frame', action='store_true',
                       help='Save first frame as test image')
    
    args = parser.parse_args()
    
    # Construct RTSP URL
    if args.ip:
        rtsp_url = f"rtsp://admin:admin@{args.ip}:{args.port}/{args.stream}"
    else:
        rtsp_url = args.url
    
    # Try common RTSP URL formats
    rtsp_urls_to_try = [
        rtsp_url,
        rtsp_url.replace('/stream1', '/h264'),
        rtsp_url.replace('/stream1', '/main'),
        rtsp_url.replace('/stream1', '/video'),
        rtsp_url.replace('/stream1', ''),
    ]
    
    print("Trying RTSP URLs:")
    for url in rtsp_urls_to_try:
        print(f"  - {url}")
    
    success = False
    for url in rtsp_urls_to_try:
        print(f"\nTrying: {url}")
        if check_rtsp_stream(url, show_stream=not args.no_display, save_frame=args.save_frame):
            success = True
            break
        time.sleep(1)
    
    if not success:
        print("\n❌ Could not connect to any RTSP URL")
        print("\nCommon RTSP URL formats:")
        print("  rtsp://admin:admin@<IP>:554/stream1")
        print("  rtsp://admin:admin@<IP>:554/h264")
        print("  rtsp://admin:admin@<IP>:554/main")
        print("\nTo find camera IP:")
        print("  1. Check camera settings/configuration")
        print("  2. Use: nmap -sn 192.168.1.0/24 (to scan network)")
        print("  3. Check router admin panel for connected devices")


if __name__ == '__main__':
    main()

