"""Full-batch Adam baseline with bias correction, without weight decay."""
import numpy as np


class Adam:
    def __init__(self, lr=0.01):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Invalid learning rate")
        self.lr = lr
        self.t = 0
        self.m = self.v = 0.0

    def step(self, net, X, y):
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            loss = net.backward(X, y)
            g = net.get_flat_grads()
            t = self.t + 1
            m = .9 * self.m + .1 * g
            v = .999 * self.v + .001 * g * g
            update = (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)
            theta = net.get_flat_params() - self.lr * update
            if not np.isfinite(theta).all() or not np.isfinite(loss):
                raise FloatingPointError("Invalid Adam state")
            net.set_flat_params(theta)
            self.t, self.m, self.v = t, m, v
            return loss
