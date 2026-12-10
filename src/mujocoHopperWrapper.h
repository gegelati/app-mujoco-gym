#ifndef MUJOCO_HOPPER_WRAPPER_H
#define MUJOCO_HOPPER_WRAPPER_H

#include <gegelati.h>
#include "mujocoWrapper.h"

class MujocoHopperWrapper : public MujocoWrapper
{
protected:



	const std::string xmlFile;
	bool useHealthyReward;
	bool exclude_current_positions_from_observation_ = true;
	// Parameters
	double forward_reward_weight = 1.0;
	double control_cost_weight_ = 1e-3;
	double healthy_reward_ = 1.0;
	bool terminate_when_unhealthy_ = true;
	std::vector<double> healthy_state_range_;
	std::vector<double> healthy_z_range_;
	std::vector<double> healthy_angle_range_;
	double reset_noise_scale_ = 5e-3;

public:

	/**
	* \brief Default constructor.
	*
	* Attributes angle and velocity are set to 0.0 by default.
	*/
	MujocoHopperWrapper(const char *pXmlFile, bool useHealthyReward_p=true, bool exclude_current_positions_from_observation = true) :
		MujocoWrapper(3, (exclude_current_positions_from_observation) ? 11:12), 
		xmlFile{pXmlFile}, useHealthyReward{useHealthyReward_p},
		exclude_current_positions_from_observation_{exclude_current_positions_from_observation}
		{
			model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
			healthy_state_range_ = {-100.0, 100.0};
			healthy_z_range_ = {0.7, float(INFINITY)};
			healthy_angle_range_ = {-0.2, 0.2};
			frame_skip_ = 4;
			initialize_simulation();
			
		};

    /**
    * \brief Copy constructor for the armLearnWrapper.
    */ 
    MujocoHopperWrapper(const MujocoHopperWrapper &other) : MujocoWrapper(other), 
		xmlFile{other.xmlFile}, useHealthyReward{other.useHealthyReward}, exclude_current_positions_from_observation_{other.exclude_current_positions_from_observation_}

	{
		model_path_ = MujocoWrapper::ExpandEnvVars(other.xmlFile);
		healthy_state_range_ = {-100.0, 100.0};
		healthy_z_range_ = {0.7, float(INFINITY)};
		healthy_angle_range_ = {-0.2, 0.2};
		frame_skip_ = 4;
		initialize_simulation();
		
    }

    ~MujocoHopperWrapper() {
        // Free visualization storage
        //mjv_freeScene(&scn_);
        //mjr_freeContext(&con_);

        // Free MuJoCo model and data
        mj_deleteData(d_);
        mj_deleteModel(m_);
    }

	/// Inherited via ReinforcementEnvironment
	virtual void reset(size_t seed = 0) override;


	/// Inherited via ReinforcementEnvironment
	virtual void applyAction(const Data::DataValue& action) override;

	/// Inherited via ReinforcementEnvironment
	virtual bool isCopyable() const override;

	/// Inherited via ReinforcementEnvironment
	virtual std::shared_ptr<Evaluation::ReinforcementEnvironment> cloneSharedPtr() const override;


	/// Inherited via ReinforcementEnvironment

	/**
	* \brief Is the pendulum considered stabilized.
	*
	* If the mean reward over the recent rewardHistory is lower than a fixed
	* threshold, then the pendulum is considered to be stable in the upward
	* position and the learningAgent has succeded in stabilizing it.
	*
	* \return true if the pendulum has been stabilized, false otherwise.
	*/
	virtual bool isTerminal() const override;


    double healthy_reward();

	void computeState();

    double control_cost(std::vector<double>& action);

    bool is_healthy() const;


};

#endif // !MUJOCOHOPPERWRAPPER_H