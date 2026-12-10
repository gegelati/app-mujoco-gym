#define _USE_MATH_DEFINES // To get M_PI
#include <math.h>

#include "mujocoAntWrapper.h"




void MujocoAntWrapper::reset(size_t seed)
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

void MujocoAntWrapper::applyAction(const Data::DataValue& action)
{
	std::vector<double> actionsID = this->getActions(action);
	auto x_pos_before = d_->xpos[3 * main_body];

	do_simulation(actionsID, frame_skip_);
	auto x_pos_after = d_->xpos[3 * main_body];
	auto x_vel = (x_pos_after - x_pos_before) / (m_->opt.timestep * frame_skip_);
	auto forward_reward = x_vel * forward_reward_weight;
	auto rewards = forward_reward;
	
	auto ctrl_cost = control_cost(actionsID);
	auto costs = ctrl_cost;
	auto reward = rewards - costs;

	this->computeState();

	double healthyReward = healthy_reward();

	// Incremente the reward.
	this->lastReward = reward + int(use_healthy_reward) * healthyReward;

	this->nbActionsExecuted++;

}

bool MujocoAntWrapper::isCopyable() const
{
	return true;
}

std::shared_ptr<Evaluation::ReinforcementEnvironment> MujocoAntWrapper::cloneSharedPtr() const
{
	return std::make_shared<MujocoAntWrapper>(*this);
}



bool MujocoAntWrapper::isTerminal() const
{
	return (terminate_when_unhealthy_ && !is_healthy());
}

double MujocoAntWrapper::healthy_reward() {
	return static_cast<double>(is_healthy() || terminate_when_unhealthy_) * healthy_reward_;
}

double MujocoAntWrapper::control_cost(std::vector<double>& action) {
	double cost = 0;
	for (auto& a : action) cost += a * a;
	return control_cost_weight_ * cost;
}


bool MujocoAntWrapper::is_healthy() const{
	for (int i = 0; i < m_->nq; i++)
		if (!std::isfinite(d_->qpos[i])) return false;
	for (int i = 0; i < m_->nv; i++)
		if (!std::isfinite(d_->qvel[i])) return false;
	return (d_->qpos[2] >= healthy_z_range_[0] &&
			d_->qpos[2] <= healthy_z_range_[1]);
}


void MujocoAntWrapper::computeState(){
	int index = 0;
	int reduction = 0;
	if(exclude_current_positions_from_observation_){
		reduction = 2;
	}
	for (int i = reduction; i < m_->nq; i++) 
	{
		setStateAt(index, d_->qpos[i]);
		index++;
	}
	for (int i = 0; i < m_->nv; i++) 
	{
		setStateAt(index, d_->qvel[i]);
		index++;
	}
}
