#pragma once
#include <stdint.h>
#include <filesystem>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/gicp.h>
#include <pcl/registration/registration.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/registration/ndt.h>

using PointType = pcl::PointXYZ;
using CloudType = pcl::PointCloud<PointType>;

enum class FineMatchMethod {
    SingleResNDT = 0,       // 单分辨率NDT
    MultiResNDT,            // 多分辨率NDT
    ICPOnly,                // 仅ICP
    GICPOnly,               // 仅GICP
    SingleResNDT_ICP,       // 单分辨率NDT + ICP
    SingleResNDT_GICP,      // 单分辨率NDT + GICP
    MultiResNDT_ICP,        // 多分辨率NDT + ICP
    MultiResNDT_GICP        // 多分辨率NDT + GICP
};

struct ICPConfig
{
    // 精匹配方法选择
    FineMatchMethod fine_match_method = FineMatchMethod::ICPOnly;
    
    // NDT target 点云选择
    bool ndt_use_downsampled_target = true;  // false: 使用原始target, true: 使用降采样target
    
    // NDT multi-resolution parameters
    double ndt_min_resolution = 0.3;       // Minimum (finest) NDT resolution
    double ndt_resolution_step = 2.0;        // Resolution multiplier per level
    int ndt_num_steps = 2;                  // Number of resolution levels
    int ndt_max_iteration = 35;             // Max iterations per level
    double ndt_transformation_epsilon = 0.0001;  // Transformation epsilon
    double ndt_step_size = 0.1;             // Step size
    double ndt_score_thresh = 0.5;          // NDT score threshold

    // ICP fine matching parameters (after NDT)
    int icp_max_iteration = 100;            // Max ICP iterations
    double icp_transformation_epsilon = 0.0;  // ICP transformation epsilon
    double icp_max_correspondence_distance = 1.5;  // Max correspondence distance
    double icp_score_thresh = 0.02;         // ICP score threshold

    // Downsample parameters before NDT/ICP
    double target_downsample_size = 0.1;   // Target cloud downsample leaf size
    double source_downsample_size = 0.1;    // Source cloud downsample leaf size
};

class ICPLocalizer
{
public:
    ICPLocalizer(const ICPConfig &config);
    
    bool loadMap(const std::string &path);
    
    void setTarget(const CloudType::Ptr &cloud);
    void setSource(const CloudType::Ptr &cloud);

    // 统一入口，根据配置选择匹配方法
    bool align(const Eigen::Matrix4f &initial_guess);

    // Get alignment result
    Eigen::Matrix4f getFinalTransformation() const { return m_final_transformation; }

    // 导出配置到文件
    bool exportConfig(const std::string &path);
    
    ICPConfig &config() { return m_config; }
    
    CloudType::Ptr getTargetMap() { return m_target_cloud; }
    CloudType::Ptr getSourceCloud() { return m_source_cloud; }
    
private:
    // ========== 基础匹配函数 ==========
    
    // 单分辨率NDT匹配
    bool matchSingleResNDT(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result);
    
    // 多分辨率NDT匹配
    bool matchMultiResNDT(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result);
    
    // ICP匹配
    bool matchICP(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result);
    
    // G-ICP匹配
    bool matchGICP(const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result);
    
    // ========== 辅助函数 ==========
    
    // Apply downsampling to clouds
    CloudType::Ptr downsampleCloud(const CloudType::Ptr &cloud, double leaf_size);

    // Perform single-level NDT matching
    bool performNDTLevel(CloudType::Ptr source, CloudType::Ptr target, 
                         double resolution, const Eigen::Matrix4f &initial_guess, Eigen::Matrix4f &result);

    ICPConfig m_config;
    
    // Original target cloud (for NDT - no downsampling)
    CloudType::Ptr m_target_cloud;
    CloudType::Ptr m_source_cloud;
    
    // Downsampled clouds (for ICP/G-ICP)
    CloudType::Ptr m_target_downsampled;
    CloudType::Ptr m_source_downsampled;
    
    // NDT and ICP/G-ICP matchers
    pcl::NormalDistributionsTransform<PointType, PointType> m_ndt;
    pcl::IterativeClosestPoint<PointType, PointType> m_icp;
    pcl::GeneralizedIterativeClosestPoint<PointType, PointType> m_gicp;
    
    // Results
    Eigen::Matrix4f m_final_transformation;
    double m_ndt_score = 0.0;
    double m_icp_score = 0.0;
};
