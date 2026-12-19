WHERE DID I LEAVE IT? PHONE-BASED OBJECT FINDING WITH VISUAL SLAM AND OBJECT TRACKING
CS-867 Computer Vision, Fall 2026 - Semester Project
Group: Hajra Anwar (539892), Hafsa Malik (<reg no>)

1. WHAT THIS PROJECT DOES
From an ordinary phone video of a room, the system builds a top-view map that places every
detected object in 3D, in centimetres. A user can type an object name to see where it is and
a walking route to it. Two recordings of the same room are compared to report which objects
were moved, removed or added.

Pipeline:
phone video -> camera calibration -> ORB-SLAM3 (camera poses) + YOLO11/ByteTrack (objects)
-> triangulation -> duplicate merging -> scale from a known object -> object map in cm
-> evaluation, change detection, search

2. RESULTS (one room, two recordings: A = original layout, B = after changes)
Position accuracy against tape measurements (distance from each object to the TV's two
top corners):
  Recording A: median error 9.5 cm, mean 12.7 cm, mean relative error 4.5% (10 objects)
  Recording B: median error 2.6 cm, mean 6.9 cm, mean relative error 2.3% (8 objects)
  Objects were 1.4 to 3.7 m from the TV. The bed has the largest error (about 45 cm)
  because the centre of a large object is not well defined.
Detection: A found 11 of 16 detectable objects, B found 13 of 14; no false detections.
  4 objects (AirPods, tissue box, shoes, cotton buds box) have no YOLO class.
Change detection: all 6 real changes found (laptop, mobile, book, bag moved; basket and
  water bottle removed). Unmoved objects agreed within 3-10 cm. Three objects were wrongly
  reported as new because recording A's map had missed them.
Scale check: TV height from the map 50.9 cm, tape 50.8 cm.
See results/ for the maps and data/ for all numbers.

3. CHANGES FROM THE PROPOSAL
- One room was evaluated (the proposal planned three), because much of the time went into
  solving SLAM drift. That room was evaluated in depth: two recordings, 18 measured
  positions, 6 changes.
- Scale comes from the TV width (89 cm) instead of an A4 sheet: the larger object gives a
  more stable scale, and its height served as an independent check.

4. OUR OWN CONTRIBUTIONS (beyond the standard tools)
- Box-fit merging test: two tracks are merged only if their joint 3D point projects inside
  the detection boxes of each track separately. Removes duplicates for small and large
  objects alike.
- Two-pass SLAM: each video is fed to ORB-SLAM3 twice so loop closure corrects drift; the
  two pose estimates per frame are compared and frames where they disagree are discarded.
- Measured evaluation in centimetres, change detection by consensus alignment (RANSAC-style
  search over point triples + Kabsch), and A* route search over the walked area.

5. REQUIREMENTS
Ubuntu, Python 3, NVIDIA GPU (for YOLO).
pip install opencv-python numpy scipy matplotlib ultralytics
ORB-SLAM3 built from source (https://github.com/UZ-SLAMLab/ORB_SLAM3).
Our modified Examples/Monocular/mono_tum.cc is in code/orbslam3/. Changes: it writes a
per-frame tracking_log.csv to the sequence folder, and also saves CameraTrajectory.txt.
Copy it over the original and rebuild (cd build && make mono_tum).
Settings file with our calibration: code/orbslam3/iphone16_3000.yaml (copy into
ORB_SLAM3/Examples/Monocular/).

6. FOLDER STRUCTURE
code/            all scripts (run from the project folder, which holds A/, B/, videos/)
code/orbslam3/   SLAM settings and modified mono_tum.cc
code/calibration.ipynb   camera calibration (Google Colab)
data/gt_A.csv, gt_B.csv  tape measurements: distance of each object to TV corners P1, P2
data/A, data/B   final outputs per recording (poses, detections, object positions,
                 scale, TV corner clicks, evaluation)
data/changes.csv, found_missed.csv
results/         maps, galleries, change map, search results
Raw videos (too large for the zip): <Google Drive link>

7. HOW TO RUN (example for recording A; replace A with B for the other)
Step 1 - Calibration: run code/calibration.ipynb on the checkerboard video. Output: camera
  matrix and distortion (already entered in the scripts and the yaml file).
Step 2 - Frames:  python3 video_to_tum.py videos/A.mov A
Step 3 - Two-pass SLAM:
  make A2/rgb.txt listing the frames twice (second pass offset in time), link A2/rgb to A/rgb,
  ./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/iphone16_3000.yaml <path>/A2
  copy KeyFrameTrajectory.txt and CameraTrajectory.txt from ORB_SLAM3/ into A2/
Step 4 - Camera poses:
  A: python3 frames_to_poses.py A 100 6000   (per-frame poses, rotation check, frames < 6000)
  B: python3 kf_poses.py B                   (keyframe poses from both passes)
Step 5 - Detection and tracking:  python3 detect_track.py videos/A.mov A/detections.csv
Step 6 - 3D objects:  python3 triangulate.py A
Step 7 - Naming:      python3 show_objects.py A videos/A.mov   then   python3 name_objects.py A
Step 8 - Scale and accuracy:  python3 scale_eval.py A videos/A.mov gt_A.csv
          (asks to click the TV's top-left, top-right, bottom-left corners in several views;
           clicks are saved to A/tv_clicks.csv and reused)
Step 9 - Changes (needs A and B):  python3 detect_changes.py
Step 10 - Detection counts:  python3 found_missed.py
Step 11 - Search:  python3 find.py laptop     (last-seen answer + route)
                   python3 search.py B mobile (search one recording)
The data/ folder already holds the outputs of steps 2-9, so steps 9-11 can be run directly
after copying data/A, data/B and the csv files into the project folder.

8. LIMITATIONS
- Objects outside YOLO's 80 classes cannot be found; similar objects are confused (a
  face-down phone was labelled "remote"), so final names were assigned manually.
- Large objects (bed) have no precise centre.
- Scale depends on one reference object; a poorly observed reference shifts all distances.
- Monocular SLAM drifts without loop closure; the two-pass method is needed.
