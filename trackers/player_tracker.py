from ultralytics import YOLO
import cv2
import pickle
import sys

sys.path.append('../')
from utils import measure_distance, get_center_of_bbox


class PlayerTracker:
    def __init__(self, model_path):
        """
        Initializes the PlayerTracker class.

        :param model_path: Path to the trained YOLO model.
        """
        # Load the YOLO model from the given model path
        self.model = YOLO(model_path)

    def choose_and_filter_players(self, court_keypoints, player_detections):
        """
        Chooses the players closest to the court keypoints and filters detections accordingly.

        :param court_keypoints: Coordinates of key points on the court.
        :param player_detections: A list of player detections for each frame.
        :return: A filtered list of player detections, containing only the chosen players.
        """
        # Get detections from the first frame
        player_detections_first_frame = player_detections[0]

        # Choose players based on proximity to court keypoints
        chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)

        # Filter detections for each frame to include only chosen players
        filtered_player_detections = []
        for player_dict in player_detections:
            # Filter player_dict to include only the chosen players
            filtered_player_dict = {
                track_id: bbox
                for track_id, bbox in player_dict.items()
                if track_id in chosen_player
            }
            filtered_player_detections.append(filtered_player_dict)

        return filtered_player_detections

    def choose_players(self, court_keypoints, player_dict):
        """
        Chooses the two players closest to the court keypoints based on their bounding box center.

        :param court_keypoints: Coordinates of key points on the court.
        :param player_dict: Dictionary of detected players with track_id as keys and bounding boxes as values.
        :return: List of track_ids of the chosen players (closest to court keypoints).
        """
        distances = []

        # Calculate the distance between each player's center and the court keypoints
        for track_id, bbox in player_dict.items():
            player_center = get_center_of_bbox(bbox)

            min_distance = float("inf")
            # Compare distances to each court keypoint
            for i in range(0, len(court_keypoints), 2):
                court_keypoint = (court_keypoints[i], court_keypoints[i + 1])
                distance = measure_distance(player_center, court_keypoint)
                if distance < min_distance:
                    min_distance = distance

            # Append the player's track_id and minimum distance to the list
            distances.append((track_id, min_distance))

        # Sort the distances in ascending order (closest first)
        distances.sort(key=lambda x: x[1])

        # Choose the first two closest players
        chosen_players = [distances[0][0], distances[1][0]]
        return chosen_players

    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        """
        Detects players in a list of video frames and optionally reads/saves the detections.

        :param frames: List of video frames to process.
        :param read_from_stub: Flag to indicate if detections should be loaded from a file.
        :param stub_path: Path to the file where detections are saved/loaded.
        :return: A list of player detections for each frame.
        """
        player_detections = []

        # If read_from_stub is True, load player detections from a saved file
        if read_from_stub and stub_path is not None:
            with open(stub_path, "rb") as f:
                player_detections = pickle.load(f)
            return player_detections

        # If not reading from a file, detect players in each frame
        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)

        # If a stub path is provided, save the player detections for future use
        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(player_detections, f)

        return player_detections

    def detect_frame(self, frame):
        """
        Detects players in a single frame using the YOLO model.

        :param frame: The frame to process.
        :return: A dictionary of track_ids and corresponding bounding boxes of detected players.
        """
        # Use the YOLO model to track objects in the frame
        results = self.model.track(frame, persist=True)[0]

        # Get the mapping of class IDs to class names
        id_name_dict = results.names

        player_dict = {}

        # Loop through the detected bounding boxes
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])  # Track ID of the detected object
            result = box.xyxy.tolist()[0]  # Bounding box coordinates (x1, y1, x2, y2)
            object_cls_id = box.cls.tolist()[0]  # Class ID of the detected object
            object_cls_name = id_name_dict[object_cls_id]  # Class name from the ID

            # If the object is a "person", store its track ID and bounding box
            if object_cls_name == "person":
                player_dict[track_id] = result

        return player_dict

    def draw_bboxes(self, video_frames, player_detections):
        """
        Draws bounding boxes and player IDs on the video frames for visualization.

        :param video_frames: List of video frames to process.
        :param player_detections: List of player detections for each frame.
        :return: List of frames with bounding boxes and player IDs drawn on them.
        """
        output_video_frames = []

        # Loop through each frame and its corresponding player detections
        for frame, player_dict in zip(video_frames, player_detections):
            # Draw bounding boxes and player IDs for each player detected in the frame
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = bbox  # Bounding box coordinates
                # Add player ID as text above the bounding box
                cv2.putText(
                    frame,
                    f"Player ID: {track_id}",
                    (int(bbox[0]), int(bbox[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),  # Red color
                    2,
                )
                # Draw the bounding box
                cv2.rectangle(
                    frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2
                )
            # Append the processed frame to the output list
            output_video_frames.append(frame)

        return output_video_frames
