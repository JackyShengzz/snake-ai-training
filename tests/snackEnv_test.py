import numpy as np

class SnakeEnv: 
    def __init__(self, n=11, seed=0):   
        self.n = n 
        self.rng = np.random.RandomState(seed) 
        self.reset()

    def reset(self):
         c = self.n // 2 
         self.snake = [(c, c), (c, c-1), (c, c-2)]
         self.dir = (0, 1) 
         self._spawn_food()
         self.steps = 0
         self.alive = True
         return self._obs()
    
    def _spawn_food(self):
         empty = [(i,j) for i in range(self.n) for j in range(self.n) if (i,j) not in self.snake]
         self.food = empty[self.rng.randint(len(empty))]
    
    def step(self, action:int):
        """action: 0左转, 1直行, 2右转"""
        self.dir = self._turn(self.dir, action)
        head = self.snake[0]
        new_head = (head[0] + self.dir[0], head[1] + self.dir[1])
        self.steps += 1

        reward, done = -0.01, False

        if not (0 <= new_head[0] < self.n and 0 <= new_head[1] < self.n) or new_head in self.snake:
            return self._obs(), -1.0, True, {}