#!/usr/bin/env python3
"""
Find available camera endpoints (MJPEG, RTSP, etc.) for Seeed Studio camera
Helps discover the fastest connection method
"""

import requests
import argparse
from urllib.parse import urlparse

def test_endpoint(url, timeout=2):
    """Test if an endpoint is accessible"""
    try:
        response = requests.get(url, timeout=timeout, stream=True, auth=('admin', 'admin'))
        if response.status_code == 200:
            content_type = response.headers.get('Content-Type', '')
            if 'multipart' in content_type or 'mjpeg' in content_type.lower() or 'jpeg' in content_type.lower():
                return True, "MJPEG stream"
            elif 'video' in content_type.lower():
                return True, "Video stream"
            else:
                return True, f"Accessible (Content-Type: {content_type})"
        return False, f"Status: {response.status_code}"
    except requests.exceptions.Timeout:
        return False, "Timeout"
    except requests.exceptions.ConnectionError:
        return False, "Connection refused"
    except Exception as e:
        return False, str(e)

def find_endpoints(ip, port=80, username='admin', password='admin'):
    """Find available endpoints on camera"""
    base_url = f"http://{username}:{password}@{ip}:{port}"
    
    print("=" * 60)
    print("Camera Endpoint Discovery")
    print("=" * 60)
    print(f"Camera IP: {ip}")
    print(f"Testing common endpoints...")
    print("=" * 60)
    
    # Common MJPEG/stream endpoints
    endpoints = [
        '/mjpeg',
        '/stream',
        '/video',
        '/live',
        '/cam',
        '/camera',
        '/img/video.mjpeg',
        '/video/mjpeg',
        '/api/video/stream',
        '/api/mjpeg',
        '/webcam',
        '/snapshot',
    ]
    
    found_endpoints = []
    
    for endpoint in endpoints:
        url = f"{base_url}{endpoint}"
        print(f"\nTesting: {url}")
        success, info = test_endpoint(url)
        if success:
            print(f"  ✅ FOUND: {info}")
            found_endpoints.append((url, info))
        else:
            print(f"  ❌ {info}")
    
    # Test RTSP
    print(f"\nTesting RTSP endpoints...")
    rtsp_urls = [
        f"rtsp://{username}:{password}@{ip}:554/live",
        f"rtsp://{username}:{password}@{ip}:554/stream1",
        f"rtsp://{username}:{password}@{ip}:554/h264",
        f"rtsp://{username}:{password}@{ip}:554/main",
    ]
    
    for rtsp_url in rtsp_urls:
        print(f"  RTSP URL: {rtsp_url} (test manually with OpenCV)")
    
    print("\n" + "=" * 60)
    if found_endpoints:
        print("✅ Found endpoints:")
        for url, info in found_endpoints:
            print(f"  - {url} ({info})")
        print("\n💡 Use the fastest endpoint (usually MJPEG) for best performance")
    else:
        print("⚠️  No HTTP endpoints found. RTSP may be the only option.")
        print("   Use: rtsp://admin:admin@192.168.42.1:554/live")
    print("=" * 60)
    
    return found_endpoints

def main():
    parser = argparse.ArgumentParser(description='Find available camera endpoints')
    parser.add_argument('--ip', type=str, default='192.168.42.1',
                       help='Camera IP address (default: 192.168.42.1)')
    parser.add_argument('--port', type=int, default=80,
                       help='HTTP port (default: 80)')
    parser.add_argument('--user', type=str, default='admin',
                       help='Username (default: admin)')
    parser.add_argument('--pass', type=str, dest='password', default='admin',
                       help='Password (default: admin)')
    
    args = parser.parse_args()
    
    find_endpoints(args.ip, args.port, args.user, args.password)

if __name__ == '__main__':
    main()

