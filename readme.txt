WHERE DID I LEAVE IT? Finding objects in a room using a phone camera
CS-867 Computer Vision, Fall 2026 - Semester Project
Hajra Anwar (539892), Hafsa Malik (537063)

Code:   https://github.com/hajraanwar157/CV_project
Videos and calibration notebook (too large for the zip):
        https://drive.google.com/drive/folders/143pT4TtYDUAdTTMd8EhS9PkJqyWda4aM?usp=sharing


WHAT IT DOES
We record a room with a phone and the system builds a top-view map with every detected
object placed in centimetres. You can type an object's name to see where it is and a route
to it. If the room is recorded again later, the two maps are compared to show what was
moved, removed or added.

How it works: calibrate the camera -> ORB-SLAM3 gives the camera path -> YOLO11 + ByteTrack
find and follow objects -> triangulate each object in 3D -> merge duplicates -> set the
scale from the TV (89 cm wide) -> map, search and change detection.


RESULTS (one room, recorded twice: A = original, B = after we moved things)
- Position error against tape measurements: A median 9.5 cm (mean 12.7), B median 2.6 cm
  (mean 6.9). The bed is off by about 45 cm since a big object has no clear centre.
- Detection: 11 of 16 objects found in A, 13 of 14 in B, no false detections.
- Changes: all 6 real changes found (laptop, mobile, book and bag moved; basket and water
  bottle removed). Objects that stayed put agreed within 3-10 cm.
- Scale check: the TV height from our map is 50.9 cm, the tape says 50.8 cm.
Maps and pictures are in results/, all numbers are in data/.


WHAT WE ADDED OURSELVES
- Box-fit merging: two tracks count as the same object only if the merged 3D point falls
  inside the boxes of each track. This fixed duplicates (we first had 9 beds).
- Two-pass SLAM: each video is run through ORB-SLAM3 twice so loop closure fixes drift,
  and frames where the two passes disagree are dropped. This brought B from 37-60 cm
  errors down to 6.9 cm.
- Change detection by aligning the two maps (RANSAC + Kabsch), and A* route search.

Changes from our proposal: we tested one room instead of three (most of the time went into
fixing SLAM drift), and used the TV for scale instead of an A4 sheet.


SETUP
Ubuntu, Python 3, an NVIDIA GPU for YOLO.
  pip install opencv-python numpy scipy matplotlib ultralytics
ORB-SLAM3 built from source: https://github.com/UZ-SLAMLab/ORB_SLAM3
Copy code/orbslam3/mono_tum.cc over Examples/Monocular/mono_tum.cc and rebuild
(cd build && make mono_tum). Our version also saves CameraTrajectory.txt and a per-frame
tracking_log.csv. Copy code/orbslam3/iphone16_3000.yaml into Examples/Monocular/.


FOLDERS
code/      all scripts, plus our ORB-SLAM3 settings in code/orbslam3/
data/      outputs for A and B, tape measurements (gt_A.csv, gt_B.csv), changes.csv
results/   object maps, galleries, change map, search results, demo video


HOW TO RUN (shown for A; use B for the other recording)
1. Calibrate: run the calibration notebook (Drive link above) on the checkerboard video.
2. Frames:    python3 video_to_tum.py videos/A.mov A
3. SLAM:      python3 make_twopass.py A   (frames listed twice in A2/), then run
              ./Examples/Monocular/mono_tum Vocabulary/ORBvoc.txt Examples/Monocular/iphone16_3000.yaml <path>/A2
              and copy KeyFrameTrajectory.txt and CameraTrajectory.txt into A2/
4. Poses:     python3 frames_to_poses.py A 100 6000     (for B: python3 kf_poses.py B)
5. Detect:    python3 detect_track.py videos/A.mov A/detections.csv
6. 3D:        python3 triangulate.py A
7. Names:     python3 show_objects.py A videos/A.mov, then python3 name_objects.py A
8. Accuracy:  python3 scale_eval.py A videos/A.mov gt_A.csv   (click the TV corners)
9. Changes:   python3 detect_changes.py
10. Counts:   python3 found_missed.py
11. Search:   python3 find.py laptop    or    python3 search.py B mobile
To skip the long steps, copy data/A, data/B and the csv files into the project folder and
start from step 9.


LIMITATIONS
- Only YOLO's 80 classes can be found, and look-alikes get mixed up (a face-down phone was
  called a remote), so we named the final objects by hand.
- Big objects like the bed have no exact centre.
- Everything is scaled from one object, so a badly seen TV would shift all distances.
