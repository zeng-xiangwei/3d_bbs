find_path(cpu_bbs3d_INCLUDE_DIRS cpu_bbs3d
  HINTS 
    /home/xiangweizeng/3D_slam/3d_bbs/bbs3d/include
)

find_library(cpu_bbs3d_LIBRARY NAMES cpu_bbs3d
  HINTS 
    /home/xiangweizeng/3D_slam/3d_bbs/build
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(cpu_bbs3d DEFAULT_MSG cpu_bbs3d_INCLUDE_DIRS cpu_bbs3d_LIBRARY)