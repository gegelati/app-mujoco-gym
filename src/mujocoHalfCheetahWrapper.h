#ifndef MUJOCO_HALF_CHEETAH_WRAPPER_H
#define MUJOCO_HALF_CHEETAH_WRAPPER_H

#include <gegelati.h>
#include "mujocoWrapper.h"

class MujocoHalfCheetahWrapper : public MujocoWrapper
{
protected:


	const std::string xmlFile;

    // Parameters
    double forward_reward_weight = 1.0;
    double control_cost_weight_ = 0.1;
    double reset_noise_scale_ = 0.1;
    bool exclude_current_positions_from_observation_ = true;

public:



	MujocoHalfCheetahWrapper(const char *pXmlFile, bool exclude_current_positions_from_observation = true) :
		MujocoWrapper(6, (exclude_current_positions_from_observation) ? 17:18), xmlFile{pXmlFile},
		exclude_current_positions_from_observation_{exclude_current_positions_from_observation}
		{
			model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
			initialize_simulation();
		};

    /**
    * \brief Copy constructor for the armLearnWrapper.
    */ 
    MujocoHalfCheetahWrapper(const MujocoHalfCheetahWrapper &other) : MujocoWrapper(other),
	xmlFile{other.xmlFile}, exclude_current_positions_from_observation_{other.exclude_current_positions_from_observation_}
	{   
		model_path_ = MujocoWrapper::ExpandEnvVars(other.xmlFile);
		initialize_simulation();

    }

    ~MujocoHalfCheetahWrapper() {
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

    double control_cost(std::vector<double>& action);


	void computeState();



};

#endif // !MUJOCO_HALF_CHEETAH_WRAPPER_H