#ifndef MUJOCO_HUMANOID_WRAPPER_H
#define MUJOCO_HUMANOID_WRAPPER_H

#include <gegelati.h>
#include "mujocoWrapper.h"

class MujocoHumanoidWrapper : public MujocoWrapper
{
protected:
    const std::string xmlFile;

    bool use_healthy_reward;
    bool exclude_current_positions_from_observation_;
    double forward_reward_weight_ = 1.25;
    double control_cost_weight_ = 0.1;
    double healthy_reward_ = 5.0;
    bool terminate_when_unhealthy_ = true;
    double contact_cost_weight_ = 5e-4;
    std::vector<double> healthy_z_range_ = {1.0, 2.0};
    std::vector<double> contact_force_range_ = {-1.0, 1.0};
    double reset_noise_scale_ = 1e-2;

public:

    // Constructeur
    MujocoHumanoidWrapper(const char *pXmlFile, 
                          bool useHealthyReward = true,
                          bool excludeCurrentPositionsFromObservation = true) :
        MujocoWrapper(17, excludeCurrentPositionsFromObservation ? 376 : 378),
        xmlFile{pXmlFile},
        use_healthy_reward{useHealthyReward},
        exclude_current_positions_from_observation_{excludeCurrentPositionsFromObservation}
    {
        model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
        initialize_simulation();
        
    }

    MujocoHumanoidWrapper(const MujocoHumanoidWrapper &other) :
        MujocoWrapper(other),
        xmlFile{other.xmlFile},
        use_healthy_reward{other.use_healthy_reward},
        exclude_current_positions_from_observation_{other.exclude_current_positions_from_observation_},
        forward_reward_weight_{other.forward_reward_weight_},
        control_cost_weight_{other.control_cost_weight_},
        healthy_reward_{other.healthy_reward_},
        terminate_when_unhealthy_{other.terminate_when_unhealthy_},
        healthy_z_range_{other.healthy_z_range_},
        reset_noise_scale_{other.reset_noise_scale_}
    {
        model_path_ = MujocoWrapper::ExpandEnvVars(other.xmlFile);
        initialize_simulation();

        
    }


    ~MujocoHumanoidWrapper() {
        mj_deleteData(d_);
        mj_deleteModel(m_);
    }

    virtual void reset(size_t seed = 0) override;
    virtual void applyAction(const Data::DataValue& action) override;
    virtual bool isCopyable() const override;
    virtual std::shared_ptr<Evaluation::ReinforcementEnvironment> cloneSharedPtr() const override;

	/// Inherited via ReinforcementEnvironment
    virtual bool isTerminal() const override;

    double healthy_reward();
    double control_cost(std::vector<double>& action);
    std::vector<double> contact_forces();
    double contact_cost();
    bool is_healthy() const;
    std::array<double, 2> massCenter() const;
    virtual void computeState();

    
};

#endif // MUJOCO_HUMANOID_WRAPPER_H
