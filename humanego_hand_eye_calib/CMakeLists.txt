cmake_minimum_required(VERSION 3.0.2)
project(humanego_hand_eye_calib)

find_package(catkin REQUIRED COMPONENTS rospy sensor_msgs cv_bridge)
catkin_package(CATKIN_DEPENDS rospy sensor_msgs cv_bridge)

catkin_install_python(
  PROGRAMS scripts/ros_image_bridge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY config launch src DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
  PATTERN "__pycache__" EXCLUDE
)
install(FILES README.md DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
install(FILES scripts/_bootstrap.py scripts/_run_conda.sh
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scripts
)
install(PROGRAMS
  scripts/generate_board.py
  scripts/collect_samples.py
  scripts/solve_hand_eye.py
  scripts/verify_hand_eye.py
  scripts/run_generate_board.sh
  scripts/run_collect.sh
  scripts/run_solve.sh
  scripts/run_verify.sh
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scripts
)
