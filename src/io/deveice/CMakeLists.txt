cmake_minimum_required(VERSION 3.10)
project(deveice LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

find_package(rclcpp REQUIRED)
find_package(utils REQUIRED)
find_package(app_config REQUIRED)
find_package(serial REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBUSB REQUIRED libusb-1.0)

set(MV_CAMERA_SDK_PATH "/opt/MVS" CACHE PATH "Path to Hikvision MVS SDK")
set(MV_CAMERA_INCLUDE_DIR "${MV_CAMERA_SDK_PATH}/include")
set(MV_CAMERA_LIB_DIR "${MV_CAMERA_SDK_PATH}/lib/64")

if(NOT EXISTS "${MV_CAMERA_LIB_DIR}/libMvCameraControl.so")
  message(FATAL_ERROR "Hikvision camera library not found at: ${MV_CAMERA_LIB_DIR}/libMvCameraControl.so")
endif()

# MindVision SDK（可选）
set(MINDVISION_SDK_PATH "/opt/MindVision" CACHE PATH "Path to MindVision SDK")
set(MINDVISION_INCLUDE_DIR "${MINDVISION_SDK_PATH}")
set(MINDVISION_LIB_DIR "${MINDVISION_SDK_PATH}/x64")

if(EXISTS "${MINDVISION_LIB_DIR}/libMVSDK.so")
  set(HAS_MINDVISION ON)
  message(STATUS "MindVision SDK found, enabling MindVision camera support")
else()
  set(HAS_MINDVISION OFF)
  message(STATUS "MindVision SDK not found, building without MindVision support")
endif()

# ====================================================================================
# deveice_camera
# ====================================================================================
set(deveice_CAMERA_SOURCES
  camera/src/hikcamera.cpp
  camera/src/camera.cpp
)
if(HAS_MINDVISION)
  list(APPEND deveice_CAMERA_SOURCES camera/src/mindvision.cpp)
endif()

add_library(deveice_camera STATIC ${deveice_CAMERA_SOURCES})
add_library(deveice::camera ALIAS deveice_camera)
set_target_properties(deveice_camera PROPERTIES EXPORT_NAME camera)

target_include_directories(deveice_camera
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/camera/include>
    $<INSTALL_INTERFACE:include>
    ${MV_CAMERA_INCLUDE_DIR}
    ${LIBUSB_INCLUDE_DIRS}
)

target_link_libraries(deveice_camera
  PUBLIC
    ${OpenCV_LIBS}
    yaml-cpp
    utils::utils
    app_config::app_config
    pthread
    ${LIBUSB_LIBRARIES}
    ${MV_CAMERA_LIB_DIR}/libMvCameraControl.so
    ${MV_CAMERA_LIB_DIR}/libMvCameraControlWrapper.so
)

if(HAS_MINDVISION)
  target_include_directories(deveice_camera PUBLIC ${MINDVISION_INCLUDE_DIR})
  target_link_libraries(deveice_camera PUBLIC ${MINDVISION_LIB_DIR}/libMVSDK.so)
  target_compile_definitions(deveice_camera PUBLIC HAS_MINDVISION)
endif()

target_compile_options(deveice_camera PRIVATE ${LIBUSB_CFLAGS_OTHER})

ament_target_dependencies(deveice_camera
  PUBLIC
    rclcpp
    utils
    app_config
)

# ====================================================================================
# deveice_gimbal
# ====================================================================================
add_library(deveice_gimbal STATIC
  gimbal/src/gimbal.cpp
)
add_library(deveice::gimbal ALIAS deveice_gimbal)
set_target_properties(deveice_gimbal PROPERTIES EXPORT_NAME gimbal)

target_include_directories(deveice_gimbal
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gimbal/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(deveice_gimbal
  PUBLIC
    yaml-cpp
    utils::utils
    app_config::app_config
    serial::serial
)

ament_target_dependencies(deveice_gimbal
  PUBLIC
    rclcpp
    utils
    app_config
    serial
)

# ====================================================================================
# deveice_imu
# ====================================================================================
add_library(deveice_imu STATIC
  imu/src/imu_driver.cpp
)
add_library(deveice::imu ALIAS deveice_imu)
set_target_properties(deveice_imu PROPERTIES EXPORT_NAME imu)

target_include_directories(deveice_imu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/imu/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(deveice_imu
  PUBLIC
    Eigen3::Eigen
    utils::utils
    app_config::app_config
    serial::serial
)

ament_target_dependencies(deveice_imu
  PUBLIC
    Eigen3
    utils
    app_config
    serial
)



# ====================================================================================
# deveice_lower_dart
# ====================================================================================
add_library(deveice_lower_dart STATIC
  lower_dart/src/lower_dart.cpp
  lower_dart/src/dart_simulator.cpp
)
add_library(deveice::lower_dart ALIAS deveice_lower_dart)
set_target_properties(deveice_lower_dart PROPERTIES EXPORT_NAME lower_dart)

target_include_directories(deveice_lower_dart
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lower_dart/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(deveice_lower_dart
  PUBLIC
    Eigen3::Eigen
    yaml-cpp
    utils::utils
    app_config::app_config
    serial::serial
)

ament_target_dependencies(deveice_lower_dart
  PUBLIC
    rclcpp
    utils
    app_config
    serial
    Eigen3
)

# ====================================================================================
# deveice_lower_sentry
# ====================================================================================
add_library(deveice_lower_sentry STATIC
  lower_sentry/src/lower_sentry.cpp
)
add_library(deveice::lower_sentry ALIAS deveice_lower_sentry)
set_target_properties(deveice_lower_sentry PROPERTIES EXPORT_NAME lower_sentry)

target_include_directories(deveice_lower_sentry
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lower_sentry/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/gimbal/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(deveice_lower_sentry
  PUBLIC
    deveice_gimbal
    Eigen3::Eigen
    yaml-cpp
    utils::utils
    app_config::app_config
    serial::serial
)

ament_target_dependencies(deveice_lower_sentry
  PUBLIC
    rclcpp
    utils
    app_config
    serial
    Eigen3
)

# ====================================================================================
# 集成共享库
# ====================================================================================
set(deveice_PUBLIC_INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/camera/include
  ${CMAKE_CURRENT_SOURCE_DIR}/gimbal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/imu/include
  ${CMAKE_CURRENT_SOURCE_DIR}/lower_dart/include
  ${CMAKE_CURRENT_SOURCE_DIR}/lower_sentry/include
  ${MV_CAMERA_INCLUDE_DIR}
  ${LIBUSB_INCLUDE_DIRS}
)

if(HAS_MINDVISION)
  list(APPEND deveice_PUBLIC_INCLUDE_DIRS ${MINDVISION_INCLUDE_DIR})
endif()

set(deveice_DUMMY_SRC ${CMAKE_CURRENT_BINARY_DIR}/deveice_force_link.cpp)
if(NOT EXISTS ${deveice_DUMMY_SRC})
  file(WRITE ${deveice_DUMMY_SRC}
    "namespace deveice {\n"
    "void force_link_symbols() {}\n"
    "}\n")
endif()
set_source_files_properties(${deveice_DUMMY_SRC} PROPERTIES GENERATED TRUE)

add_library(deveice SHARED ${deveice_DUMMY_SRC})
add_library(deveice::deveice ALIAS deveice)

set(deveice_MODULE_LIBS
  deveice_camera
  deveice_gimbal
  deveice_imu
  deveice_lower_dart
  deveice_lower_sentry
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_link_libraries(deveice
    PRIVATE
      -Wl,--whole-archive
      ${deveice_MODULE_LIBS}
      -Wl,--no-whole-archive
    PUBLIC
      ${OpenCV_LIBS}
      Eigen3::Eigen
      yaml-cpp
      utils::utils
      app_config::app_config
      serial::serial
      pthread
      ${LIBUSB_LIBRARIES}
      ${MV_CAMERA_LIB_DIR}/libMvCameraControl.so
      ${MV_CAMERA_LIB_DIR}/libMvCameraControlWrapper.so
  )
else()
  target_link_libraries(deveice
    PRIVATE
      ${deveice_MODULE_LIBS}
    PUBLIC
      ${OpenCV_LIBS}
      Eigen3::Eigen
      yaml-cpp
      utils::utils
      app_config::app_config
      serial::serial
      pthread
      ${LIBUSB_LIBRARIES}
      ${MV_CAMERA_LIB_DIR}/libMvCameraControl.so
      ${MV_CAMERA_LIB_DIR}/libMvCameraControlWrapper.so
  )
endif()

if(HAS_MINDVISION)
  target_link_libraries(deveice PUBLIC ${MINDVISION_LIB_DIR}/libMVSDK.so)
  target_compile_definitions(deveice PUBLIC HAS_MINDVISION)
endif()

ament_target_dependencies(deveice
  PUBLIC
    rclcpp
    utils
    app_config
    serial
    Eigen3
)

target_include_directories(deveice
  PUBLIC
    "$<BUILD_INTERFACE:${deveice_PUBLIC_INCLUDE_DIRS}>"
    $<INSTALL_INTERFACE:include>
    ${MV_CAMERA_INCLUDE_DIR}
    ${LIBUSB_INCLUDE_DIRS}
)

if(HAS_MINDVISION)
  target_include_directories(deveice PUBLIC ${MINDVISION_INCLUDE_DIR})
endif()

set_target_properties(deveice PROPERTIES
  BUILD_RPATH "${MV_CAMERA_LIB_DIR};${MINDVISION_LIB_DIR}"
  INSTALL_RPATH "${MV_CAMERA_LIB_DIR};${MINDVISION_LIB_DIR}"
)

# ====================================================================================
# 安装与导出
# ====================================================================================
install(
  TARGETS
    deveice
  EXPORT deveiceTargets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)

foreach(dir IN ITEMS camera/include gimbal/include imu/include lower_dart/include lower_sentry/include)
  install(
    DIRECTORY ${dir}/
    DESTINATION include
  )
endforeach()

install(
  DIRECTORY imu/config/
  DESTINATION share/${PROJECT_NAME}/imu/config
  OPTIONAL
)

install(
  EXPORT deveiceTargets
  FILE deveiceTargets.cmake
  NAMESPACE deveice::
  DESTINATION share/${PROJECT_NAME}/cmake
)

set(deveice_EXPORT_INCLUDE_DIRS
  include
  ${MV_CAMERA_INCLUDE_DIR}
  ${LIBUSB_INCLUDE_DIRS}
)

if(HAS_MINDVISION)
  list(APPEND deveice_EXPORT_INCLUDE_DIRS ${MINDVISION_INCLUDE_DIR})
endif()

ament_export_include_directories(${deveice_EXPORT_INCLUDE_DIRS})
ament_export_targets(deveiceTargets HAS_LIBRARY_TARGET)
ament_export_dependencies(
  rclcpp
  utils
  app_config
  serial
  Eigen3
  OpenCV
  yaml-cpp
)

install(
  FILES package.xml
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)

  add_executable(test_hik_frame_audit camera/test/test_hik_frame_audit.cpp)
  target_include_directories(test_hik_frame_audit PRIVATE camera/include)
  target_link_libraries(test_hik_frame_audit deveice_camera)
  add_test(NAME test_hik_frame_audit COMMAND test_hik_frame_audit)

  add_executable(test_hik_roi_policy camera/test/test_hik_roi_policy.cpp)
  target_include_directories(test_hik_roi_policy PRIVATE camera/include)
  target_link_libraries(test_hik_roi_policy deveice_camera)
  add_test(NAME test_hik_roi_policy COMMAND test_hik_roi_policy)

  add_executable(test_gimbal_protocol_safety gimbal/test/test_gimbal_protocol_safety.cpp)
  target_include_directories(test_gimbal_protocol_safety PRIVATE gimbal/include)
  target_link_libraries(test_gimbal_protocol_safety deveice_gimbal utils::utils)
  add_test(NAME test_gimbal_protocol_safety COMMAND test_gimbal_protocol_safety)

  install(TARGETS test_hik_frame_audit test_hik_roi_policy test_gimbal_protocol_safety
    RUNTIME DESTINATION lib/${PROJECT_NAME}
  )

  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
