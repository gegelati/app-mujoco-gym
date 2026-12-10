#ifndef MUJOCO_DOUBLE_PENDULUM_WRAPPER_H
#define MUJOCO_DOUBLE_PENDULUM_WRAPPER_H

#include <gegelati.h>
#include "mujocoWrapper.h"

class MujocoDoublePendulumWrapper : public MujocoWrapper
{
protected:


	const std::string xmlFile;
	// Parameters
	double reset_noise_scale_ = 0.1;
public:

	




	/**
	* \brief Default constructor.
	*
	* Attributes angle and velocity are set to 0.0 by default.
	*/
	MujocoDoublePendulumWrapper(const char *pXmlFile) :
		MujocoWrapper(1, 11), 
		xmlFile{pXmlFile}
		{
			model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
			initialize_simulation();
			
		};

    /**
    * \brief Copy constructor for the armLearnWrapper.
    */ 
    MujocoDoublePendulumWrapper(const MujocoDoublePendulumWrapper &other) : MujocoWrapper(other),
	xmlFile{other.xmlFile}
	{
		model_path_ = MujocoWrapper::ExpandEnvVars(xmlFile);
		initialize_simulation();
    }

    ~MujocoDoublePendulumWrapper() {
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


};

#endif // !MUJOCO_DOUBLE_PENDULUM_WRAPPER_H