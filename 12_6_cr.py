

import numpy as np
import random
from collections import deque
from dataclasses import dataclass

import pygame
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# Game / Env constants
# ---------------------------

LANE_GRASS = 0
LANE_ROAD  = 1
LANE_RIVER = 2
LANE_RAIL  = 3

ACTION_STAY    = 0
ACTION_LEFT    = 1
ACTION_RIGHT   = 2
ACTION_FORWARD = 3

ACTIONS = [ACTION_STAY, ACTION_LEFT, ACTION_RIGHT, ACTION_FORWARD]


@dataclass
class LaneConfig:
    lane_type: int
    direction: int      # -1 (left) or +1 (right); 0 for grass
    speed: int          # cells per step (usually 1)
    density: float      # probability of hazard/log spawn per cell


class Lane:
    """
    One horizontal lane in the world.
    For road/rail: hazards = cars/trains (bad to overlap with).
    For river: hazards = logs (must stand on them).
    For grass: no hazards.
    """
    def __init__(self, width, config: LaneConfig):
        self.width = width
        self.config = config
        # hazards are stored as boolean array of length width
        self.hazards = np.zeros(width, dtype=bool)

        # For non-grass lanes, initialize a random pattern of hazards
        if self.config.lane_type in (LANE_ROAD, LANE_RIVER, LANE_RAIL):
            for x in range(self.width):
                if random.random() < self.config.density:
                    self.hazards[x] = True

    def step(self):
        """Move hazards according to lane dynamics and spawn new ones."""
        if self.config.lane_type == LANE_GRASS:
            return

        # Shift hazards
        if self.config.direction != 0 and self.config.speed > 0:
            shift = self.config.direction * self.config.speed
            self.hazards = np.roll(self.hazards, shift)

        # Spawn new hazards at one side with some probability
        spawn_prob = self.config.density
        if self.config.direction == 1:  # moving right -> new appears on left
            if random.random() < spawn_prob:
                self.hazards[0] = True
        elif self.config.direction == -1:  # moving left -> new appears on right
            if random.random() < spawn_prob:
                self.hazards[-1] = True

        # (Optional) randomly clear cells to create gaps
        clear_prob = 0.05
        for x in range(self.width):
            if self.hazards[x] and random.random() < clear_prob:
                self.hazards[x] = False


class CrossyRoadEnv:
    def __init__(
        self,
        width=9,
        height=15,
        forward_reward=1.0,
        death_penalty=-5.0,
        stay_penalty=-0.01,
        max_idle_steps_bottom=30,
        seed=None,
        easy_mode=False,   # <-- add this
    ):
        self.width = width
        self.height = height
        self.forward_reward = forward_reward
        self.death_penalty = death_penalty
        self.stay_penalty = stay_penalty
        self.max_idle_steps_bottom = max_idle_steps_bottom
        self.easy_mode = easy_mode         # <-- store it

        self.rng = random.Random(seed)
        np.random.seed(seed)

        self.agent_start_row = 1
        self.agent_row = self.agent_start_row
        self.reset()


    # ---------------------------
    # Environment core
    # ---------------------------

    def reset(self):
        """Reset episode and return initial observation."""
        self.score = 0
        self.done = False
        self.steps_since_forward = 0  # for "cut off from bottom"

        # Agent starts roughly center in x
        self.agent_x = self.width // 2

        # Create initial lanes (bottom few are grass for safety)
        self.lanes = deque(maxlen=self.height)
        for i in range(self.height):
            if i <= self.agent_row:
                lane = self._make_grass_lane()
            else:
                lane = self._sample_random_lane()
            self.lanes.append(lane)

        return self._get_obs()

    def step(self, action):
        """
        action in {0: stay, 1: left, 2: right, 3: forward}
        returns obs, reward, done, info
        """
        if self.done:
            raise RuntimeError("Call reset() before calling step() on a finished episode.")

        reward = 0.0

        # 1) Apply agent action (horizontal + optional "forward")
        if action == ACTION_LEFT:
            if self.agent_x > 0:
                self.agent_x -= 1
            self.steps_since_forward += 1
        elif action == ACTION_RIGHT:
            if self.agent_x < self.width - 1:
                self.agent_x += 1
            self.steps_since_forward += 1
        elif action == ACTION_STAY:
            reward += self.stay_penalty
            self.steps_since_forward += 1
        elif action == ACTION_FORWARD:
            # "Forward" means environment scrolls down one lane.
            reward += self.forward_reward
            self.score += 1
            self.steps_since_forward = 0  # reset idle counter
            # Drop bottom lane, add a new one at the top
            self.lanes.popleft()
            self.lanes.append(self._sample_random_lane())
        else:
            self.steps_since_forward += 1

        # 2) Step all lanes (move hazards/logs)
        for lane in self.lanes:
            lane.step()

        # 3) Check collisions and terminal conditions
        current_lane = self.lanes[self.agent_row]
        lane_type = current_lane.config.lane_type
        hazards = current_lane.hazards

        dead = False
        if lane_type in (LANE_ROAD, LANE_RAIL):
            # Cars/trains: collision if hazard at agent's position
            if hazards[self.agent_x]:
                dead = True
        elif lane_type == LANE_RIVER:
            # Must be on a log; if no log under agent -> dead
            if not hazards[self.agent_x]:
                dead = True

        # Camping at bottom: if you sit near bottom too long -> die
        if self.steps_since_forward > self.max_idle_steps_bottom and self.agent_row <= 2:
            dead = True

        if dead:
            reward += self.death_penalty
            self.done = True

        obs = self._get_obs()
        info = {"score": self.score}

        return obs, reward, self.done, info

    # ---------------------------
    # Lane generation
    # ---------------------------

    def _make_grass_lane(self):
        cfg = LaneConfig(
            lane_type=LANE_GRASS,
            direction=0,
            speed=0,
            density=0.0,
        )
        return Lane(self.width, cfg)

    def _sample_random_lane(self):
        lane_type = self._sample_lane_type()

        if lane_type == LANE_GRASS:
            return self._make_grass_lane()

        if lane_type == LANE_ROAD:
            direction = self.rng.choice([-1, 1])
            density = 0.05 if self.easy_mode else 0.15  # much fewer cars when training
            cfg = LaneConfig(
                lane_type=LANE_ROAD,
                direction=direction,
                speed=1,
                density=density,
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RIVER:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RIVER,
                direction=direction,
                speed=1,
                density=0.2,
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RAIL:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RAIL,
                direction=direction,
                speed=1,
                density=0.08,
            )
            return Lane(self.width, cfg)

        return self._make_grass_lane()



    def _sample_lane_type(self):
        """
        Sample lane type.
        In easy_mode: only grass + road.
        Otherwise: full mix.
        """
        last_types = [lane.config.lane_type for lane in list(self.lanes)[-3:]] if len(self.lanes) > 0 else []

        if self.easy_mode:
            types = [LANE_GRASS, LANE_ROAD]
            probs = np.array([0.7, 0.3], dtype=float)  # mostly grass
        else:
            types = [LANE_GRASS, LANE_ROAD, LANE_RIVER, LANE_RAIL]
            probs = np.array([0.35, 0.35, 0.2, 0.1], dtype=float)

            if last_types.count(LANE_RIVER) >= 2:
                probs[types.index(LANE_RIVER)] *= 0.1
            if last_types.count(LANE_ROAD) >= 2:
                probs[types.index(LANE_ROAD)] *= 0.1

        probs = probs / probs.sum()
        return self.rng.choices(types, weights=probs, k=1)[0]



    # ---------------------------
    # Observation
    # ---------------------------

    def _get_obs(self):
        """
        Returns an array of shape (height, width, 3):

        channel 0: lane type normalized in [0, 1]  (0,1,2,3)/3
        channel 1: hazard/log presence (0 or 1)
        channel 2: agent presence (0 or 1)
        """
        obs = np.zeros((self.height, self.width, 3), dtype=np.float32)

        for row, lane in enumerate(self.lanes):
            lane_type = lane.config.lane_type
            obs[row, :, 0] = lane_type / 3.0
            obs[row, lane.hazards, 1] = 1.0

        obs[self.agent_row, self.agent_x, 2] = 1.0
        return obs

    # ---------------------------
    # Optional ASCII render (debug)
    # ---------------------------

    def render_ascii(self):
        lane_symbols = {
            LANE_GRASS: "G",
            LANE_ROAD:  "R",
            LANE_RIVER: "V",
            LANE_RAIL:  "T",
        }

        lines = []
        for row, lane in enumerate(self.lanes):
            lane_type = lane.config.lane_type
            base = lane_symbols[lane_type]
            line_chars = []
            for x in range(self.width):
                c = base
                if lane.hazards[x]:
                    if lane_type == LANE_RIVER:
                        c = "o"  # log
                    elif lane_type == LANE_RAIL:
                        c = "X"  # train
                    else:
                        c = "x"  # car
                if row == self.agent_row and x == self.agent_x:
                    c = "A"
                line_chars.append(c)
            lines.append("".join(line_chars))

        print("\n".join(reversed(lines)))
        print(f"Score: {self.score}")


# ============================================================
# DQN IMPLEMENTATION
# ============================================================

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state.astype(np.float32), action, float(reward), next_state.astype(np.float32), float(done))
        )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
        )

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, input_dim, num_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_shape,
        num_actions,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=2000,  # steps
        buffer_capacity=50000,
        batch_size=64,
        target_update_freq=1000,
        device=None,
    ):
        self.state_dim = int(np.prod(state_shape))
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.online_net = DQN(self.state_dim, num_actions).to(self.device)
        self.target_net = DQN(self.state_dim, num_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # epsilon schedule
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.total_steps = 0

    def epsilon(self):
        # exponential decay
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-1.0 * self.total_steps / self.epsilon_decay)

    def select_action(self, state, eval_mode=False):
        """
        state: np array (H, W, C)
        """
        state_flat = torch.from_numpy(state.flatten()).float().unsqueeze(0).to(self.device)

        if eval_mode:
            with torch.no_grad():
                q_values = self.online_net(state_flat)
                action = int(torch.argmax(q_values, dim=1).item())
            return action

        eps = self.epsilon()
        self.total_steps += 1

        if random.random() < eps:
            return random.randrange(self.num_actions)
        else:
            with torch.no_grad():
                q_values = self.online_net(state_flat)
                action = int(torch.argmax(q_values, dim=1).item())
            return action

    def push_transition(self, s, a, r, ns, done):
        self.replay_buffer.push(s, a, r, ns, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states = torch.from_numpy(states.reshape(self.batch_size, -1)).float().to(self.device)
        next_states = torch.from_numpy(next_states.reshape(self.batch_size, -1)).float().to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        dones = torch.from_numpy(dones).float().to(self.device)

        # Q(s, a)
        q_values = self.online_net(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target = rewards + self.gamma * next_q_values * (1.0 - dones)

        loss = nn.MSELoss()(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
        self.optimizer.step()

        # update target periodically
        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()


def train_dqn(
    num_episodes=1200,          # was 500 / 300 before
    max_steps_per_episode=400,
    render_every=None,
):
    env = CrossyRoadEnv(
        width=9,
        height=15,
        seed=42,
        easy_mode=True,         # <--- important
        forward_reward=1.0,
        death_penalty=-5.0,
        stay_penalty=-0.01,
        max_idle_steps_bottom=40,
    )
    state_shape = env._get_obs().shape
    agent = DQNAgent(state_shape, num_actions=len(ACTIONS), epsilon_decay=2000)

    scores = []
    episode_rewards = []
    episode_scores = []

    for ep in range(num_episodes):
        state = env.reset()
        ep_reward = 0.0

        for t in range(max_steps_per_episode):
            if render_every is not None and ep % render_every == 0:
                env.render_ascii()

            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.push_transition(state, action, reward, next_state, done)
            loss = agent.train_step()

            state = next_state
            ep_reward += reward

            if done:
                break
        episode_rewards.append(ep_reward)
        episode_scores.append(info["score"])

        scores.append(info["score"])
        avg_score = np.mean(scores[-20:])
        print(
            f"Episode {ep+1}/{num_episodes} | "
            f"reward={ep_reward:.1f} | score={info['score']} | "
            f"avg_score(20)={avg_score:.2f} | eps={agent.epsilon():.3f}"
        )
    import matplotlib.pyplot as plt

    window = 20
    scores = episode_scores
    scores_ma = np.convolve(scores, np.ones(window)/window, mode="valid")

    plt.figure()
    plt.plot(scores, alpha=0.3)  # raw
    plt.plot(range(window-1, len(scores)), scores_ma)  # moving average
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.title("DQN Training Score (raw + 20-ep moving avg)")
    plt.savefig("training_scores_smooth.png")
    plt.close()


    return env, agent
def evaluate_agent(agent, env, episodes=50):
    scores = []
    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a = agent.select_action(s, eval_mode=True)  # greedy
            s, r, done, info = env.step(a)
        scores.append(info["score"])
    print("Eval mean score:", np.mean(scores), "std:", np.std(scores))



# ============================================================
# PYGAME GUI
# ============================================================

CELL_SIZE = 40
MARGIN = 2

# simple colors
COLOR_BG = (30, 30, 40)
COLOR_GRASS = (60, 170, 60)
COLOR_ROAD = (80, 80, 80)
COLOR_RIVER = (40, 90, 160)
COLOR_RAIL = (120, 80, 40)
COLOR_HAZARD = (200, 60, 60)   # cars/trains
COLOR_LOG = (230, 200, 120)
COLOR_AGENT = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)


def draw_env(screen, env, font):
    screen.fill(COLOR_BG)
    height, width = env.height, env.width

    for row in range(height):
        lane = env.lanes[row]
        lane_type = lane.config.lane_type

        if lane_type == LANE_GRASS:
            base_color = COLOR_GRASS
        elif lane_type == LANE_ROAD:
            base_color = COLOR_ROAD
        elif lane_type == LANE_RIVER:
            base_color = COLOR_RIVER
        elif lane_type == LANE_RAIL:
            base_color = COLOR_RAIL
        else:
            base_color = (100, 100, 100)

        for col in range(width):
            x = col * CELL_SIZE
            y = (height - 1 - row) * CELL_SIZE  # top row is max index

            rect = pygame.Rect(x + MARGIN, y + MARGIN, CELL_SIZE - 2*MARGIN, CELL_SIZE - 2*MARGIN)
            pygame.draw.rect(screen, base_color, rect)

            # hazards
            if lane.hazards[col]:
                if lane_type == LANE_RIVER:
                    pygame.draw.rect(screen, COLOR_LOG, rect)
                else:
                    pygame.draw.rect(screen, COLOR_HAZARD, rect)

            # agent
            if row == env.agent_row and col == env.agent_x:
                pygame.draw.circle(
                    screen,
                    COLOR_AGENT,
                    (x + CELL_SIZE // 2, y + CELL_SIZE // 2),
                    CELL_SIZE // 3,
                )

    # HUD
    hud_y = height * CELL_SIZE + 10
    score_text = font.render(f"Score: {env.score}", True, COLOR_TEXT)
    screen.blit(score_text, (10, hud_y))


def play_human():
    pygame.init()
    env = CrossyRoadEnv(width=9, height=13, seed=123)
    height, width = env.height, env.width

    screen_width = width * CELL_SIZE
    screen_height = height * CELL_SIZE + 40
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Crossy Road - Human Play")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    state = env.reset()
    done = False

    while True:
        action = ACTION_STAY  # default if no key

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            action = ACTION_LEFT
        elif keys[pygame.K_RIGHT]:
            action = ACTION_RIGHT
        elif keys[pygame.K_UP]:
            action = ACTION_FORWARD
        elif keys[pygame.K_SPACE]:
            action = ACTION_STAY

        if not done:
            state, reward, done, info = env.step(action)

        draw_env(screen, env, font)
        if done:
            over_text = font.render("Dead! Press R to reset.", True, (255, 80, 80))
            screen.blit(over_text, (10, height * CELL_SIZE + 10))

        pygame.display.flip()
        clock.tick(5)  # 10 FPS

        # reset
        if done and keys[pygame.K_r]:
            state = env.reset()
            done = False


def watch_trained_agent(agent, episodes=5):
    pygame.init()
    env = CrossyRoadEnv(width=9, height=15, seed=999, easy_mode=False)
    height, width = env.height, env.width

    screen_width = width * CELL_SIZE
    screen_height = height * CELL_SIZE + 40
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Crossy Road - Trained Agent")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    for ep in range(episodes):
        state = env.reset()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            action = agent.select_action(state, eval_mode=True)
            state, reward, done, info = env.step(action)

            draw_env(screen, env, font)
            pygame.display.flip()
            clock.tick(10)

        pygame.time.delay(1000)


def evaluate_random_agent(env, episodes=50):
    scores = []
    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a = np.random.randint(0, len(ACTIONS))  # random action
            s, r, done, info = env.step(a)
        scores.append(info["score"])
    print("Random mean score:", np.mean(scores), "std:", np.std(scores))
    return scores
def watch_random_agent(episodes=5):
    pygame.init()
    env = CrossyRoadEnv(width=9, height=13, seed=999, easy_mode=True)
    height, width = env.height, env.width

    screen_width = width * CELL_SIZE
    screen_height = height * CELL_SIZE + 40
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("Crossy Road - Random Agent")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    for ep in range(episodes):
        state = env.reset()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            # RANDOM ACTION
            action = np.random.randint(0, len(ACTIONS))

            state, reward, done, info = env.step(action)

            draw_env(screen, env, font)
            pygame.display.flip()
            clock.tick(5)   # slow for screen recording

        pygame.time.delay(1000)



if __name__ == "__main__":
    # --- choose what to do here ---

    # 1) Train the DQN agent:
    # watch_random_agent(episodes=10)
    env, agent = train_dqn(num_episodes=300)
    eval_env = CrossyRoadEnv(width=9, height=15, seed=123, easy_mode=True)
    print("=== Trained agent ===")
    evaluate_agent(agent, eval_env, episodes=50)

    # print("=== Random agent ===")
    evaluate_random_agent(eval_env, episodes=50)

    # # 2) Then watch the trained agent:
    # watch_trained_agent(agent, episodes=5)

    # 3) Or just play yourself:
    # play_human()
