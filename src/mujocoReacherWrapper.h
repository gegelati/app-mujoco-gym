#ifndef MUJOCO_REACHER_WRAPPER_H
#define MUJOCO_REACHER_WRAPPER_H

#include <gegelati.h>
#include "mujocoWrapper.h"

class MujocoReacherWrapper : public MujocoWrapper
{
protected:

	const std::string xmlFile;

    // Parameters
	double reward_distance_weight = 1.0;
	double reward_control_weight = 1.0;
	double reset_noise_scale_pos = 0.1;
	double reset_noise_scale_vel = 0.005;
public:



	/**
	* \brief Default constructor.
	*
	* Attributes angle and velocity are set to 0.0 by default.
	*/
	MujocoReacherWrapper(const char *pXmlFile) :
		MujocoWrapper(2, 11, 50), xmlFile{pXmlFile}
		{
			model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
			frame_skip_ = 2;
			initialize_simulation();
		};

    /**
    * \brief Copy constructor for the armLearnWrapper.
    */ 
    MujocoReacherWrapper(const MujocoReacherWrapper &other) : MujocoWrapper(other), xmlFile{other.xmlFile}
	{   
		model_path_ = MujocoWrapper::ExpandEnvVars(other.xmlFile);
		frame_skip_ = 2;
		initialize_simulation();
    }

    ~MujocoReacherWrapper() {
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

	void computeState();

    double control_cost(std::vector<double>& action);

	std::string ExpandEnvVars(const std::string &str);


};

#endif // !MUJOCOANTWRAPPER_H