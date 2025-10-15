import cv2  # OpenCV library for video processing

def read_video(video_path):
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    frames = []

    # Read frames one by one
    while True:
        ret, frame = cap.read()
        if not ret:
            # Break the loop if no frame is returned (end of video)
            break
        frames.append(frame)  # Add frame to list

    cap.release()  # Release the video capture object
    return frames  # Return the list of frames


import os  # For handling file system operations

def save_video(output_video_frames, output_video_path):
    if not output_video_frames:
        print("No frames to save.")  # Handle case when no frames are passed
        return

    # Create the output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    # Get frame dimensions from the first frame
    height, width = output_video_frames[0].shape[:2]
    # Define the codec and create VideoWriter object (MP4 format)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'MJPG' for .avi output

    # Create a VideoWriter object with filename, codec, FPS, and frame size
    out = cv2.VideoWriter(output_video_path, fourcc, 24, (width, height))

    if not out.isOpened():
        # Check if VideoWriter was initialized properly
        print(f"Failed to open VideoWriter for {output_video_path}")
        return

    # Write each frame to the video file
    for frame in output_video_frames:
        out.write(frame)

    out.release()  # Release the VideoWriter object
