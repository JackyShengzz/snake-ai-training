import numpy as np

class SnakeEnv: 
    def __init__(self, n=11, seed=0):   
        self.n = n #默认11
        self.rng = np.random.RandomState(seed) #种子伪随机
        self.reset()#调用reset

    def reset(self):
         c = snakePosition = self.n // 2  #“//”为整除
         #默认蛇复活在地图中心
         self.snake = [(c, c), (c, c-1), (c, c-2)]#默认长度3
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
        
        self.snake = [new_head] + self.snake
        if new_head == self.food:
            reward = 1.0
            self._spawn_food()
        else:
            self.snake.pop()

        # 防止无限拖延
        if self.steps > self.n * self.n * 4:
            done = True
        return self._obs(), reward, done, {}
    
    def _turn(self, d, action):
        dirs = [(-1,0),(0,1),(1,0),(0,-1)]  # 上右下左（逆时针）
        idx = dirs.index(self._cardinal(d))
        if action == 0:   idx = (idx - 1) % 4
        elif action == 2: idx = (idx + 1) % 4
        return dirs[idx]

    def _cardinal(self, d):
        return (int(np.sign(d[0])), 0) if abs(d[0]) > abs(d[1]) else (0, int(np.sign(d[1])))

    def _obs(self):
        head = self.snake[0]
        dx = (self.food[0] - head[0]) / (self.n - 1)
        dy = (self.food[1] - head[1]) / (self.n - 1)

        dirs = [(-1,0),(0,1),(1,0),(0,-1)]
        onehot = np.zeros(4, dtype=np.float32)
        onehot[dirs.index(self._cardinal(self.dir))] = 1.0

        def hit(step):
            return not (0 <= step[0] < self.n and 0 <= step[1] < self.n) or step in self.snake

        left  = self._turn(self.dir, 0)
        front = self.dir
        right = self._turn(self.dir, 2)
        danger = np.array([
            hit((head[0]+front[0], head[1]+front[1])),
            hit((head[0]+left[0],  head[1]+left[1] )),
            hit((head[0]+right[0], head[1]+right[1]))
        ], dtype=np.float32)

        head_norm = np.array([head[0]/(self.n-1), head[1]/(self.n-1)], dtype=np.float32)
        return np.concatenate([onehot, [dx,dy], danger, head_norm]).astype(np.float32)

if __name__ == "__main__":
    env = SnakeEnv()
    s = env.reset()
    steps = 0
    done = False
    while not done and steps < 50:
        a = np.random.randint(0,3)
        s, r, done, _ = env.step(a)
        steps += 1
    print("env smoke test ok, steps:", steps)
