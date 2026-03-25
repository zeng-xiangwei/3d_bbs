#include "icp_localizer.h"
#include <glog/logging.h>
#include <cmath>
#include <fstream>

ICPLocalizer::ICPLocalizer(const ICPConfig& config) : m_config(config) {
  m_target_cloud.reset(new CloudType);
  m_source_cloud.reset(new CloudType);
  m_target_downsampled.reset(new CloudType);
  m_source_downsampled.reset(new CloudType);
}

bool ICPLocalizer::loadMap(const std::string& path) {
  if (!std::filesystem::exists(path)) {
    LOG(ERROR) << "Map file not found: " << path;
    return false;
  }
  pcl::PCDReader reader;
  reader.read(path, *m_target_cloud);
  LOG(INFO) << "Loaded map from " << path << ", points size: " << m_target_cloud->size();
  
  // Apply downsampling to target cloud
  if (m_config.target_downsample_size > 0) {
    m_target_downsampled = downsampleCloud(m_target_cloud, m_config.target_downsample_size);
  } else {
    pcl::copyPointCloud(*m_target_cloud, *m_target_downsampled);
  }
  LOG(INFO) << "Target downsampled to: " << m_target_downsampled->size() << " points";
  
  return true;
}

void ICPLocalizer::setTarget(const CloudType::Ptr& cloud) {
  pcl::copyPointCloud(*cloud, *m_target_cloud);
  
  // Apply downsampling to target cloud
  if (m_config.target_downsample_size > 0) {
    m_target_downsampled = downsampleCloud(m_target_cloud, m_config.target_downsample_size);
  } else {
    pcl::copyPointCloud(*m_target_cloud, *m_target_downsampled);
  }
  LOG(INFO) << "Target downsampled to: " << m_target_downsampled->size() << " points";
}

void ICPLocalizer::setSource(const CloudType::Ptr& cloud) {
  pcl::copyPointCloud(*cloud, *m_source_cloud);
  
  // Apply downsampling to source cloud
  if (m_config.source_downsample_size > 0) {
    m_source_downsampled = downsampleCloud(m_source_cloud, m_config.source_downsample_size);
  } else {
    pcl::copyPointCloud(*m_source_cloud, *m_source_downsampled);
  }
  LOG(INFO) << "Source downsampled to: " << m_source_downsampled->size() << " points";
}

CloudType::Ptr ICPLocalizer::downsampleCloud(const CloudType::Ptr& cloud, double leaf_size) {
  pcl::VoxelGrid<PointType> voxel_filter;
  voxel_filter.setLeafSize(leaf_size, leaf_size, leaf_size);
  voxel_filter.setInputCloud(cloud);
  
  CloudType::Ptr filtered(new CloudType);
  voxel_filter.filter(*filtered);
  
  return filtered;
}

// ========== 统一入口 ==========

bool ICPLocalizer::align(const Eigen::Matrix4f &initial_guess) {
  // 首先检查点云是否有效
  if (m_target_downsampled->size() == 0 || m_source_downsampled->size() == 0) {
    LOG(ERROR) << "Target or source cloud is empty";
    return false;
  }
  
  // 根据配置选择匹配方法
  switch (m_config.fine_match_method) {
    case FineMatchMethod::SingleResNDT:
      LOG(INFO) << "Using method: SingleResNDT";
      return matchSingleResNDT(initial_guess, m_final_transformation);
      
    case FineMatchMethod::MultiResNDT:
      LOG(INFO) << "Using method: MultiResNDT";
      return matchMultiResNDT(initial_guess, m_final_transformation);
      
    case FineMatchMethod::ICPOnly:
      LOG(INFO) << "Using method: ICPOnly";
      return matchICP(initial_guess, m_final_transformation);
      
    case FineMatchMethod::GICPOnly:
      LOG(INFO) << "Using method: GICPOnly";
      return matchGICP(initial_guess, m_final_transformation);
      
    case FineMatchMethod::SingleResNDT_ICP: {
      LOG(INFO) << "Using method: SingleResNDT + ICP";
      Eigen::Matrix4f ndt_result;
      if (!matchSingleResNDT(initial_guess, ndt_result)) return false;
      return matchICP(ndt_result, m_final_transformation);
    }
    
    case FineMatchMethod::SingleResNDT_GICP: {
      LOG(INFO) << "Using method: SingleResNDT + G-ICP";
      Eigen::Matrix4f ndt_result;
      if (!matchSingleResNDT(initial_guess, ndt_result)) return false;
      return matchGICP(ndt_result, m_final_transformation);
    }
    
    case FineMatchMethod::MultiResNDT_ICP: {
      LOG(INFO) << "Using method: MultiResNDT + ICP";
      Eigen::Matrix4f ndt_result;
      if (!matchMultiResNDT(initial_guess, ndt_result)) return false;
      return matchICP(ndt_result, m_final_transformation);
    }
    
    case FineMatchMethod::MultiResNDT_GICP: {
      LOG(INFO) << "Using method: MultiResNDT + G-ICP";
      Eigen::Matrix4f ndt_result;
      if (!matchMultiResNDT(initial_guess, ndt_result)) return false;
      return matchGICP(ndt_result, m_final_transformation);
    }
    
    default:
      LOG(ERROR) << "Unknown fine match method";
      return false;
  }
}

// ========== 基础匹配函数 ==========

bool ICPLocalizer::performNDTLevel(CloudType::Ptr source, CloudType::Ptr target, 
                                     double resolution, const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result) {
  // Configure NDT
  m_ndt.setResolution(resolution);
  m_ndt.setMaximumIterations(m_config.ndt_max_iteration);
  m_ndt.setTransformationEpsilon(m_config.ndt_transformation_epsilon);
  m_ndt.setStepSize(m_config.ndt_step_size);
  m_ndt.setInputSource(source);
  m_ndt.setInputTarget(target);
  
  CloudType::Ptr aligned(new CloudType);
  m_ndt.align(*aligned, initial_guess);
  
  if (!m_ndt.hasConverged()) {
    LOG(WARNING) << "NDT level " << resolution << "m did not converge";
    return false;
  }
  
  double score = m_ndt.getFitnessScore();
  LOG(INFO) << "NDT resolution " << resolution << "m, score: " << score;
  
  if (score > m_config.ndt_score_thresh) {
    LOG(WARNING) << "NDT score " << score << " exceeds threshold " << m_config.ndt_score_thresh;
    return false;
  }
  
  result = m_ndt.getFinalTransformation().cast<float>();
  m_ndt_score = score;
  return true;
}

bool ICPLocalizer::matchSingleResNDT(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result) {
  // 单分辨率NDT：使用最小分辨率（最精细）
  double resolution = m_config.ndt_min_resolution;
  LOG(INFO) << "Single resolution NDT, resolution: " << resolution << " m";
  
  // 根据配置选择 target 点云
  CloudType::Ptr target_cloud = m_config.ndt_use_downsampled_target ? m_target_downsampled : m_target_cloud;
  
  if (target_cloud->size() == 0 || m_source_downsampled->size() == 0) {
    LOG(ERROR) << "Target or source cloud is empty";
    return false;
  }
  
  LOG(INFO) << "Target points: " << target_cloud->size() 
            << ", Source points: " << m_source_downsampled->size();
  
  if (performNDTLevel(m_source_downsampled, target_cloud, resolution, initial_guess, result)) {
    result = m_ndt.getFinalTransformation().cast<float>();
    return true;
  }
  return false;
}

bool ICPLocalizer::matchMultiResNDT(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result) {
  // 多分辨率NDT：从粗到细
  LOG(INFO) << "Multi resolution NDT, min resolution: " << m_config.ndt_min_resolution 
            << ", step: " << m_config.ndt_resolution_step 
            << ", num_steps: " << m_config.ndt_num_steps;
  
  // 根据配置选择 target 点云
  CloudType::Ptr target_cloud = m_config.ndt_use_downsampled_target ? m_target_downsampled : m_target_cloud;
  
  if (target_cloud->size() == 0 || m_source_downsampled->size() == 0) {
    LOG(ERROR) << "Target or source cloud is empty";
    return false;
  }
  
  LOG(INFO) << "Target points: " << target_cloud->size() 
            << ", Source points: " << m_source_downsampled->size();
  
  Eigen::Matrix4f current_guess = initial_guess;
  bool success = false;
  
  // Multi-resolution NDT: from coarse to fine
  for (int i = m_config.ndt_num_steps - 1; i >= 0; i--) {
    double resolution = m_config.ndt_min_resolution * std::pow(m_config.ndt_resolution_step, i);
    
    LOG(INFO) << "NDT level " << (m_config.ndt_num_steps - i) << "/" << m_config.ndt_num_steps 
              << ": resolution = " << resolution << " m";
    
    Eigen::Matrix4f level_result;
    if (performNDTLevel(m_source_downsampled, target_cloud, 
                       resolution, current_guess, level_result)) {
      current_guess = level_result;
      success = true;
    } else {
      LOG(WARNING) << "NDT level " << resolution << "m failed, using previous result";
    }
  }
  
  if (success) {
    result = current_guess;
    LOG(INFO) << "Multi-res NDT completed, final score: " << m_ndt_score;
  } else {
    LOG(ERROR) << "Multi-res NDT failed at all levels";
  }
  
  return success;
}

bool ICPLocalizer::matchICP(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result) {
  LOG(INFO) << "ICP matching...";
  
  // Configure ICP
  m_icp.setMaximumIterations(m_config.icp_max_iteration);
  m_icp.setTransformationEpsilon(m_config.icp_transformation_epsilon);
  m_icp.setMaxCorrespondenceDistance(m_config.icp_max_correspondence_distance);
  m_icp.setInputSource(m_source_downsampled);
  m_icp.setInputTarget(m_target_downsampled);
  
  CloudType::Ptr aligned(new CloudType);
  m_icp.align(*aligned, initial_guess);
  
  if (!m_icp.hasConverged()) {
    LOG(WARNING) << "ICP did not converge";
    return false;
  }
  
  m_icp_score = m_icp.getFitnessScore();
  LOG(INFO) << "ICP converged, score: " << m_icp_score;
  
  if (m_icp_score > m_config.icp_score_thresh) {
    LOG(WARNING) << "ICP score " << m_icp_score << " exceeds threshold " << m_config.icp_score_thresh;
    return false;
  }
  
  result = m_icp.getFinalTransformation();
  LOG(INFO) << "ICP completed";
  
  return true;
}

bool ICPLocalizer::matchGICP(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result) {
  LOG(INFO) << "G-ICP matching...";
  
  // Configure G-ICP
  m_gicp.setMaximumIterations(m_config.icp_max_iteration);
  m_gicp.setTransformationEpsilon(m_config.icp_transformation_epsilon);
  m_gicp.setMaxCorrespondenceDistance(m_config.icp_max_correspondence_distance);
  m_gicp.setInputSource(m_source_downsampled);
  m_gicp.setInputTarget(m_target_downsampled);
  
  CloudType::Ptr aligned(new CloudType);
  m_gicp.align(*aligned, initial_guess);
  
  if (!m_gicp.hasConverged()) {
    LOG(WARNING) << "G-ICP did not converge";
    return false;
  }
  
  m_icp_score = m_gicp.getFitnessScore();
  LOG(INFO) << "G-ICP converged, score: " << m_icp_score;
  
  if (m_icp_score > m_config.icp_score_thresh) {
    LOG(WARNING) << "G-ICP score " << m_icp_score << " exceeds threshold " << m_config.icp_score_thresh;
    return false;
  }
  
  result = m_gicp.getFinalTransformation();
  LOG(INFO) << "G-ICP completed";
  
  return true;
}

// ========== 配置导出 ==========

std::string getFineMatchMethodString(FineMatchMethod method) {
  switch (method) {
    case FineMatchMethod::SingleResNDT: return "SingleResNDT";
    case FineMatchMethod::MultiResNDT: return "MultiResNDT";
    case FineMatchMethod::ICPOnly: return "ICPOnly";
    case FineMatchMethod::GICPOnly: return "GICPOnly";
    case FineMatchMethod::SingleResNDT_ICP: return "SingleResNDT_ICP";
    case FineMatchMethod::SingleResNDT_GICP: return "SingleResNDT_GICP";
    case FineMatchMethod::MultiResNDT_ICP: return "MultiResNDT_ICP";
    case FineMatchMethod::MultiResNDT_GICP: return "MultiResNDT_GICP";
    default: return "Unknown";
  }
}

bool ICPLocalizer::exportConfig(const std::string& path) {
  std::ofstream file(path);
  if (!file.is_open()) {
    LOG(ERROR) << "Failed to open config file: " << path;
    return false;
  }
  
  file << "# ICP Localizer Configuration\n";
  file << "# Generated automatically\n\n";
  
  // Fine match method
  file << "# Fine match method\n";
  file << "fine_match_method: " << getFineMatchMethodString(m_config.fine_match_method) << "\n\n";
  
  // NDT target option
  file << "# NDT target cloud option\n";
  file << "ndt_use_downsampled_target: " << (m_config.ndt_use_downsampled_target ? "true" : "false") << "\n\n";
  
  // NDT parameters
  file << "# NDT parameters\n";
  file << "ndt_min_resolution: " << m_config.ndt_min_resolution << "\n";
  file << "ndt_resolution_step: " << m_config.ndt_resolution_step << "\n";
  file << "ndt_num_steps: " << m_config.ndt_num_steps << "\n";
  file << "ndt_max_iteration: " << m_config.ndt_max_iteration << "\n";
  file << "ndt_transformation_epsilon: " << m_config.ndt_transformation_epsilon << "\n";
  file << "ndt_step_size: " << m_config.ndt_step_size << "\n";
  file << "ndt_score_thresh: " << m_config.ndt_score_thresh << "\n\n";
  
  // ICP parameters
  file << "# ICP parameters\n";
  file << "icp_max_iteration: " << m_config.icp_max_iteration << "\n";
  file << "icp_transformation_epsilon: " << m_config.icp_transformation_epsilon << "\n";
  file << "icp_max_correspondence_distance: " << m_config.icp_max_correspondence_distance << "\n";
  file << "icp_score_thresh: " << m_config.icp_score_thresh << "\n\n";
  
  // Downsample parameters
  file << "# Downsample parameters\n";
  file << "target_downsample_size: " << m_config.target_downsample_size << "\n";
  file << "source_downsample_size: " << m_config.source_downsample_size << "\n";
  
  file.close();
  LOG(INFO) << "Config exported to: " << path;
  return true;
}
