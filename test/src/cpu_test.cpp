#include <cpu_bbs3d/bbs3d.hpp>
#include <pointcloud_iof/pcl_eigen_converter.hpp>
#include <pointcloud_iof/pcd_loader.hpp>

#include <test.hpp>
#include <load_yaml.hpp>
#include "icp_localizer.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include <map>

#include <pcl/common/transforms.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>

// Ground truth pose structure
struct PoseWithQuaternion {
  Eigen::Vector3d translation;
  Eigen::Quaterniond quaternion;
};

// Load ground truth poses from file
// Format: filename x y z qw qx qy qz
bool load_ground_truth(const std::string& gt_path, std::map<std::string, PoseWithQuaternion>& gt_poses) {
  std::ifstream file(gt_path);
  if (!file.is_open()) {
    std::cout << "[ERROR] Failed to open ground truth file: " << gt_path << std::endl;
    return false;
  }

  std::string line;
  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::string filename;
    double x, y, z, qx, qy, qz, qw;
    
    ss >> filename >> x >> y >> z >> qw >> qx >> qy >> qz;
    
    PoseWithQuaternion pose;
    pose.translation = Eigen::Vector3d(x, y, z);
    pose.quaternion = Eigen::Quaterniond(qw, qx, qy, qz);
    
    gt_poses[filename] = pose;
  }
  
  file.close();
  std::cout << "[Ground Truth] Loaded " << gt_poses.size() << " poses" << std::endl;
  return true;
}

// Compute translation error (meters)
double compute_translation_error(const Eigen::Isometry3d& estimated, const Eigen::Isometry3d& ground_truth) {
  Eigen::Vector3d error_t = estimated.translation() - ground_truth.translation();
  return error_t.norm();
}

// Compute rotation error (radians)
double compute_rotation_error(const Eigen::Isometry3d& estimated, const Eigen::Isometry3d& ground_truth) {
  Eigen::Matrix3d error_r = estimated.rotation().inverse() * ground_truth.rotation();
  Eigen::AngleAxisd angle_axis(error_r);
  return angle_axis.angle();
}

std::string create_date() {
  time_t t = time(nullptr);
  const tm* local_time = localtime(&t);
  std::stringstream s;
  s << "20" << local_time->tm_year - 100 << "_";
  s << local_time->tm_mon + 1 << "_";
  s << local_time->tm_mday << "_";
  s << local_time->tm_hour << "_";
  s << local_time->tm_min << "_";
  s << local_time->tm_sec;
  return (s.str());
}

BBS3DTest::BBS3DTest() {}

BBS3DTest::~BBS3DTest() {}

int BBS3DTest::run(std::string config) {
  // Load config file
  if (!load_config(config)) {
    std::cout << "[ERROR]  Loading config file failed" << std::endl;
    return 1;
  };

  // Load ground truth poses (if provided)
  std::map<std::string, PoseWithQuaternion> gt_poses;
  if (use_ground_truth) {
    if (!load_ground_truth(ground_truth_path, gt_poses)) {
      std::cout << "[WARNING] Failed to load ground truth, skipping comparison" << std::endl;
      use_ground_truth = false;
    }
  }

  // Statistics for ground truth comparison
  double sum_trans_error = 0.0;
  double sum_rot_error = 0.0;
  int num_compared = 0;

  // Load target pcds
  std::cout << "[Setting] Loading target pcds..." << std::endl;
  pcl::PointCloud<pcl::PointXYZ>::Ptr tar_cloud_ptr(new pcl::PointCloud<pcl::PointXYZ>());
  if (!pciof::load_tar_clouds(tar_path, tar_leaf_size, tar_cloud_ptr)) {
    std::cout << "[ERROR] Loading target pcd failed" << std::endl;
    return 1;
  }

  std::unique_ptr<pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>> gicp_ptr;
  if (use_gicp) {
    gicp_ptr = std::make_unique<pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>>();
    gicp_ptr->setInputTarget(tar_cloud_ptr);
  };

  // pcl to eigen
  std::vector<Eigen::Vector3d> tar_points;
  pciof::pcl_to_eigen(tar_cloud_ptr, tar_points);

  // Load source pcds
  std::cout << "[Setting] Loading source pcds..." << std::endl;
  std::vector<std::pair<std::string, pcl::PointCloud<pcl::PointXYZ>::Ptr>> src_cloud_set;
  if (!pciof::load_src_points_with_filename(src_path, min_scan_range, max_scan_range, src_leaf_size, src_cloud_set)) {
    std::cout << "[ERROR] Loading source pcds failed" << std::endl;
    return 1;
  };

  // Create output folder with date
  std::cout << "[Setting] Create output folder with date..." << std::endl;
  std::string date = create_date();
  std::string pcd_save_folder_path = output_path + "/" + date;
  boost::filesystem::create_directory(pcd_save_folder_path);

  // Open error log file for ground truth comparison (CSV format)
  std::ofstream error_log_file;
  if (use_ground_truth) {
    std::string error_log_path = pcd_save_folder_path + "/errors.csv";
    error_log_file.open(error_log_path);
    if (!error_log_file.is_open()) {
      std::cout << "[WARNING] Failed to open error log file: " << error_log_path << std::endl;
      use_ground_truth = false;
    } else {
      error_log_file << "filename,bbs_time[ms],bbs_trans_error[m],bbs_rot_error[deg],refine_time[ms],refine_trans_error[m],refine_rot_error[deg]\n";
      std::cout << "[Ground Truth] Error log file: " << error_log_path << std::endl;
    }
  }

  // Create ICPLocalizer for refine matching
  std::unique_ptr<ICPLocalizer> icp_localizer;
  if (use_ground_truth) {
    ICPConfig icp_config;
    icp_localizer = std::make_unique<ICPLocalizer>(icp_config);
    icp_localizer->loadMap(tar_path + "/map.pcd");
    
    // Export ICP config to output folder for record
    std::string icp_config_path = pcd_save_folder_path + "/icp_config.yaml";
    icp_localizer->exportConfig(icp_config_path);
    std::cout << "[Config] ICP config exported to: " << icp_config_path << std::endl;
  }

  // ====3D-BBS====
  std::unique_ptr<cpu::BBS3D> bbs3d_ptr(new cpu::BBS3D);

  // Set target points
  std::cout << "[Voxel map] Creating hierarchical voxel map..." << std::endl;
  auto initi_t1 = std::chrono::high_resolution_clock::now();
  if (bbs3d_ptr->set_voxelmaps_coords(tar_path)) {
    std::cout << "[Voxel map] Loaded voxelmaps coords directly" << std::endl;
  } else {
    bbs3d_ptr->set_tar_points(tar_points, min_level_res, max_level);
    bbs3d_ptr->set_trans_search_range(tar_points);
  }
  auto init_t2 = std::chrono::high_resolution_clock::now();
  double init_time = std::chrono::duration_cast<std::chrono::nanoseconds>(init_t2 - initi_t1).count() / 1e6;
  std::cout << "[Voxel map] Execution time: " << init_time << "[msec] " << std::endl;

  bbs3d_ptr->set_angular_search_range(min_rpy, max_rpy);
  bbs3d_ptr->set_score_threshold_percentage(score_threshold_percentage);
  if (timeout_msec > 0) {
    bbs3d_ptr->enable_timeout();
    bbs3d_ptr->set_timeout_duration_in_msec(timeout_msec);
  }

  // num_threads
  int num_threads = 4;
  bbs3d_ptr->set_num_threads(num_threads);

  // localization
  double sum_time = 0;
  int num_localized = 0;
  for (const auto& src_cloud : src_cloud_set) {
    std::cout << "-------------------------------" << std::endl;
    std::cout << "[Localize] pcd file name: " << src_cloud.first << ", points size: " << src_cloud.second->size() << std::endl;
    std::vector<Eigen::Vector3d> src_points;
    pciof::pcl_to_eigen(src_cloud.second, src_points);
    bbs3d_ptr->set_src_points(src_points);
    bbs3d_ptr->localize();

    std::cout << "[Localize] Execution time: " << bbs3d_ptr->get_elapsed_time() << "[msec] " << std::endl;
    std::cout << "[Localize] Score: " << bbs3d_ptr->get_best_score() << std::endl;

    if (!bbs3d_ptr->has_localized()) {
      if (bbs3d_ptr->has_timed_out())
        std::cout << "[Failed] Localization timed out." << std::endl;
      else
        std::cout << "[Failed] Score is below the threshold." << std::endl;
      continue;
    }

    sum_time += bbs3d_ptr->get_elapsed_time();
    num_localized++;

    pcl::PointCloud<pcl::PointXYZ>::Ptr output_cloud_ptr(new pcl::PointCloud<pcl::PointXYZ>());
    if (use_gicp) {
      gicp_ptr->setInputSource(src_cloud.second);
      gicp_ptr->align(*output_cloud_ptr, bbs3d_ptr->get_global_pose().cast<float>());

      Eigen::Isometry3d estimated_pose;
      estimated_pose.matrix() = bbs3d_ptr->get_global_pose();
      Eigen::Isometry3d ground_truth_pose;
      ground_truth_pose.matrix() = gicp_ptr->final_transformation_.cast<double>();

      Eigen::Isometry3d error = estimated_pose.inverse() * ground_truth_pose;
      double error_t = error.translation().norm();
      double error_r = Eigen::AngleAxisd(error.linear()).angle();
      std::cout << "[Localize] Translation error: " << error_t << ", Rotation error: " << error_r << std::endl;
    } else {
      pcl::transformPointCloud(*src_cloud.second, *output_cloud_ptr, bbs3d_ptr->get_global_pose());
      std::cout << "[Localize] Transformation matrix: " << std::endl;
      std::cout << bbs3d_ptr->get_global_pose() << std::endl;
    }

    // Ground truth comparison
    if (use_ground_truth) {
      // Convert filename to match ground truth format (e.g., "1" -> "1.pcd")
      std::string gt_filename = src_cloud.first + ".pcd";
      auto gt_it = gt_poses.find(gt_filename);
      if (gt_it != gt_poses.end()) {
        Eigen::Isometry3d bbs_pose;
        bbs_pose.matrix() = bbs3d_ptr->get_global_pose();
        
        Eigen::Isometry3d ground_truth_pose = Eigen::Isometry3d::Identity();
        ground_truth_pose.translation() = gt_it->second.translation;
        ground_truth_pose.linear() = gt_it->second.quaternion.toRotationMatrix();
        
        // BBS (coarse) matching error
        double bbs_trans_error = compute_translation_error(bbs_pose, ground_truth_pose);
        double bbs_rot_error = compute_rotation_error(bbs_pose, ground_truth_pose);
        double bbs_rot_error_deg = bbs_rot_error * 180.0 / M_PI;
        
        // Refine matching using NDT+ICP
        icp_localizer->setSource(src_cloud.second);
        Eigen::Matrix4f initial_guess = bbs3d_ptr->get_global_pose().cast<float>();
        
        auto refine_start = std::chrono::high_resolution_clock::now();
        bool refine_success = icp_localizer->align(initial_guess);
        auto refine_end = std::chrono::high_resolution_clock::now();
        double refine_time = std::chrono::duration_cast<std::chrono::nanoseconds>(refine_end - refine_start).count() / 1e6;
        
        double refine_trans_error = 99999;
        double refine_rot_error = 99999;
        double refine_rot_error_deg = 99999;
        
        if (refine_success) {
          Eigen::Isometry3d refine_pose;
          refine_pose.matrix() = icp_localizer->getFinalTransformation().cast<double>();
          
          refine_trans_error = compute_translation_error(refine_pose, ground_truth_pose);
          refine_rot_error = compute_rotation_error(refine_pose, ground_truth_pose);
          refine_rot_error_deg = refine_rot_error * 180.0 / M_PI;
          
          std::cout << "[Refine] Refine matching successful" << std::endl;
          std::cout << "[Refine] Time: " << refine_time << " [ms]" << std::endl;
          std::cout << "[Refine] Translation error: " << refine_trans_error << " [m], "
                    << "Rotation error: " << refine_rot_error_deg << " [deg]" << std::endl;
          
          pcl::transformPointCloud(*src_cloud.second, *output_cloud_ptr, icp_localizer->getFinalTransformation());
        } else {
          std::cout << "[Refine] Refine matching failed" << std::endl;
        }
        
        std::cout << "[Ground Truth] BBS Translation error: " << bbs_trans_error << " [m], "
                  << "BBS Rotation error: " << bbs_rot_error_deg << " [deg]" << std::endl;
        
        // Write to error log file (CSV format)
        if (error_log_file.is_open()) {
          error_log_file << gt_filename << "," << bbs3d_ptr->get_elapsed_time() << "," 
                        << bbs_trans_error << "," << bbs_rot_error_deg << ","
                        << refine_time << "," << refine_trans_error << "," 
                        << refine_rot_error_deg << "\n";
        }
        
        sum_trans_error += refine_trans_error;
        sum_rot_error += refine_rot_error;
        num_compared++;
      } else {
        std::cout << "[Ground Truth] Warning: No ground truth found for " << gt_filename << std::endl;
      }
    }
    pcl::io::savePCDFileBinary(pcd_save_folder_path + "/" + src_cloud.first + ".pcd", *output_cloud_ptr);
  }

  // Close error log file
  if (error_log_file.is_open()) {
    error_log_file.close();
  }

  if (num_localized != 0) {
    std::cout << "[Localize] Average time: " << sum_time / num_localized << "[msec] per frame" << std::endl;
  }

  // Print ground truth comparison summary
  if (use_ground_truth && num_compared > 0) {
    std::cout << "======================================" << std::endl;
    std::cout << "[Ground Truth Comparison Summary]" << std::endl;
    std::cout << "Compared frames: " << num_compared << std::endl;
    std::cout << "Average translation error: " << sum_trans_error / num_compared << " [m]" << std::endl;
    std::cout << "Average rotation error: " << sum_rot_error / num_compared << " [rad] (" 
              << sum_rot_error / num_compared * 180.0 / M_PI << " [deg])" << std::endl;
    std::cout << "======================================" << std::endl;
  }

  return 0;
}

int main(int argc, char** argv) {
  std::string config = argv[1];
  BBS3DTest test;
  return test.run(config);
}
