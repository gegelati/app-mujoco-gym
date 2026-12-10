#define _USE_MATH_DEFINES // To get M_PI
#include <math.h>
#include <algorithm>

#include "mujocoDoublePendulumWrapper.h"



bool MujocoDoublePendulumWrapper::isCopyable() const
{
	return true;
}

std::shared_ptr<Evaluation::ReinforcementEnvironment> MujocoDoublePendulumWrapper::cloneSharedPtr() const
{
	return std::make_shared<MujocoDoublePendulumWrapper>(*this);
}


void MujocoDoublePendulumWrapper::reset(size_t seed)
{
	MujocoWrapper::reset(seed);

	std::vector<double> qpos(m_->nq);
	for (size_t i = 0; i < qpos.size(); i++) {
		qpos[i] = init_qpos_[i] + this->rng.getDouble(-reset_noise_scale_, reset_noise_scale_);
	}

	std::vector<double> qvel(m_->nv);
	for (size_t i = 0; i < qvel.size(); i++) {
		qvel[i] = init_qvel_[i] + reset_noise_scale_ * this->getNormal();
	}
	mj_resetData(m_, d_);
	set_state(qpos, qvel);
	this->computeState();

}

void MujocoDoublePendulumWrapper::applyAction(const Data::DataValue& action)
{
	std::vector<double> actionsID = this->getActions(action);

	do_simulation(actionsID, frame_skip_);
	this->computeState();


	// Get x and y from d_->site_xpos[0], site index 0
	double x = d_->site_xpos[0]; // x-coordinate
	double y = d_->site_xpos[2]; // z-coordinate (vertical axis)

	double dist_penalty = 0.01 * x * x + (y - 2.0) * (y - 2.0);

	double v1 = d_->qvel[1];
	double v2 = d_->qvel[2];

	double vel_penalty = 1e-3 * v1 * v1 + 5e-3 * v2 * v2;

	double alive_bonus = 10.0;

	double reward = alive_bonus - dist_penalty - vel_penalty;


	// Incremente the reward.
	this->lastReward = reward;

	this->nbActionsExecuted++;
}


bool MujocoDoublePendulumWrapper::isTerminal() const
{
        // Check for non-finite elements
        for (int i = 0; i < m_->nq; i++)
            if (!std::isfinite(d_->qpos[i]))
                return true;
        for (int i = 0; i < m_->nv; i++)
            if (!std::isfinite(d_->qvel[i]))
                return true;

        // Get y coordinate (vertical axis) of site[0], which is z-axis
        double y = d_->site_xpos[2]; // site_xpos[0] corresponds to site 0, index 2 is z-coordinate

        return (y <= 1.0);
    }




void MujocoDoublePendulumWrapper::computeState(){
		
	setStateAt(0, d_->qpos[0]);

	setStateAt(1, sin(d_->qpos[1]));
	setStateAt(2, sin(d_->qpos[2]));

	setStateAt(3, cos(d_->qpos[1]));
	setStateAt(4, cos(d_->qpos[2]));

	// obs[5], obs[6], obs[7]: qvel[0], qvel[1], qvel[2], clipped to [-10,10]
	for (int i = 0; i < 3; i++) {
		setStateAt(5 + i, std::max(std::min(d_->qvel[i], 10.0), -10.0));
	}

	// obs[8], obs[9], obs[10]: qfrc_constraint[0], [1], [2], clipped to [-10,10]
	for (int i = 0; i < 3; i++) {
		setStateAt(8 + i, std::max(std::min(d_->qfrc_constraint[i], 10.0), -10.0));
	}

}

