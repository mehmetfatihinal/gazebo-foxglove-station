cmake_minimum_required(VERSION 3.8)
project(mergen_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/VehicleState.msg"
  "msg/LaneState.msg"
  "msg/TargetDetection.msg"
  "msg/TargetArray.msg"
  "msg/SonarTarget.msg"
  "msg/SonarTargetArray.msg"
  "srv/SetDepth.srv"
  "srv/TurnRelative.srv"
  "srv/SetMission.srv"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
