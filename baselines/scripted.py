"""
Straight-to-goal PD controller that ignores obstacles. Used for demos, for
checking the sim and visualization, and as a lower-bound baseline.
"""

import torch

from quadnav import QuadParams, state_rot


class ScriptedController:
    def __init__(self, params: QuadParams = QuadParams(), max_speed=2.5, kp=1.0, kv=2.5, k_att=8.0, max_acc=6.0):
        if params.action_mode != "ctbr":
            raise ValueError("ScriptedController outputs collective thrust and body rates (action_mode='ctbr')")
        self.p = params
        self.max_speed = max_speed
        self.kp, self.kv, self.k_att, self.max_acc = kp, kv, k_att, max_acc

    def __call__(self, state, goal):
        p = self.p
        pos, vel = state[:, 0:3], state[:, 3:6]
        rot = state_rot(state)

        v_des = self.kp * (goal - pos)
        speed = torch.linalg.vector_norm(v_des, dim=-1, keepdim=True)
        v_des = v_des * (self.max_speed / speed.clamp(min=self.max_speed))
        a_des = self.kv * (v_des - vel)
        a_norm = torch.linalg.vector_norm(a_des, dim=-1, keepdim=True)
        a_des = a_des * (self.max_acc / a_norm.clamp(min=self.max_acc))

        f = p.mass * (a_des + torch.tensor([0.0, 0.0, p.gravity], device=state.device))
        b3 = rot[:, :, 2]
        thrust = (f * b3).sum(-1).clamp(min=0.0)
        z_des = f / torch.linalg.vector_norm(f, dim=-1, keepdim=True).clamp(min=1e-6)

        err_world = torch.cross(b3, z_des, dim=-1)
        err_body = torch.einsum("bji,bj->bi", rot, err_world)  # R^T e
        rates = self.k_att * err_body
        rates[:, 2] = 0.0

        max_rate = torch.tensor(p.max_rate, device=state.device)
        action = torch.cat([(2.0 * thrust / p.max_thrust - 1.0)[:, None], rates / max_rate], dim=-1)
        return action.clamp(-1.0, 1.0)
