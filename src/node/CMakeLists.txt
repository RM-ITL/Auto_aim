cmake_minimum_required(VERSION 3.10)
project(pipeline)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(OpenCV REQUIRED)
find_package(utils REQUIRED)
find_package(app_config REQUIRED)
find_package(serial REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(autoaim_msgs REQUIRED)
find_package(deveice REQUIRED)
find_package(auto_aim REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)

add_library(pipeline_ops STATIC
  src/debug_stream.cpp
  src/ring_bag_recorder.cpp
)

target_include_directories(pipeline_ops PUBLIC
  include
)

ament_target_dependencies(pipeline_ops
  rclcpp
  Eigen3
  utils
  autoaim_msgs
  sensor_msgs
  std_msgs
  rosbag2_cpp
  rosbag2_storage
)

target_link_libraries(pipeline_ops
  ${OpenCV_LIBS}
)

add_library(direct_autoaim_app STATIC
  src/direct_app.cpp
)

target_include_directories(direct_autoaim_app PUBLIC
  include
)

ament_target_dependencies(direct_autoaim_app
  rclcpp
  Eigen3
  deveice
  auto_aim
  utils
  app_config
  serial
  autoaim_msgs
  sensor_msgs
  std_msgs
)

target_link_libraries(direct_autoaim_app
  ${OpenCV_LIBS}
  pipeline_ops
  deveice::deveice
  auto_aim::auto_aim
  app_config::app_config
)

add_executable(sentry_node
  src/sentry.cpp
)

add_executable(standard3_node
  src/standard3.cpp
)

add_executable(hero_node
  src/hero.cpp
)

target_include_directories(sentry_node PRIVATE
  include
)

target_include_directories(standard3_node PRIVATE
  include
)

target_include_directories(hero_node PRIVATE
  include
)

ament_target_dependencies(sentry_node
  rclcpp
  Eigen3
  deveice
  auto_aim
  utils
  app_config
  serial
  autoaim_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  std_msgs
)

target_link_libraries(sentry_node
  ${OpenCV_LIBS}
  pipeline_ops
  deveice::deveice
  auto_aim::auto_aim
  app_config::app_config
)

target_link_libraries(standard3_node
  direct_autoaim_app
)

target_link_libraries(hero_node
  direct_autoaim_app
)

install(TARGETS
  sentry_node
  standard3_node
  hero_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)

  add_executable(test_ring_bag_recorder test/test_ring_bag_recorder.cpp)
  target_include_directories(test_ring_bag_recorder PRIVATE include)
  target_link_libraries(test_ring_bag_recorder pipeline_ops)
  ament_target_dependencies(test_ring_bag_recorder
    rclcpp
    Eigen3
    autoaim_msgs
    sensor_msgs
    std_msgs
    rosbag2_cpp
    rosbag2_storage
  )
  add_test(NAME test_ring_bag_recorder COMMAND test_ring_bag_recorder)

  install(TARGETS test_ring_bag_recorder
    RUNTIME DESTINATION lib/${PROJECT_NAME}
  )

  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
