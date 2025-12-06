import numpy as np
import random
from collections import deque
from dataclasses import dataclass

import pygame
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# CONSTANTS
# ============================================================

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
    density: float      # spawn probability / "crowdedness"


# ============================================================
# LANE
# ============================================================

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
        self.hazards = np.zeros(width, dtype=bool)

        if self.config.lane_type in (LANE_ROAD, LANE_RIVER, LANE_RAIL):
            if self.config.lane_type == LANE_RIVER:
                # Initialize river as blocks of 2–3 logs with at least 1 gap
                x = 0
                while x < self.width:
                    if random.random() < self.config.density:
                        block_len = random.choice([2, 3])
                        for i in range(block_len):
                            if x + i < self.width:
                                self.hazards[x + i] = True
                        x += block_len + 1  # gap after block
                    else:
                        x += 1
            else:
                # Road / rail: individual hazards
                for x in range(self.width):
                    if random.random() < self.config.density:
                        self.hazards[x] = True

    def step(self):
        """Move hazards according to lane dynamics and spawn new ones."""
        if self.config.lane_type == LANE_GRASS:
            return

        # Shift hazards according to direction and speed
        if self.config.direction != 0 and self.config.speed > 0:
            shift = self.config.direction * self.config.speed
            self.hazards = np.roll(self.hazards, shift)

        # Special spawning for rivers: 2–3-wide blocks, with gaps
        if self.config.lane_type == LANE_RIVER:
            edge_span = 3  # check first/last few cells so we don't connect blocks

            if self.config.direction == 1:
                # Moving right: new logs enter on the LEFT
                edge_occupied = self.hazards[:edge_span].any()
                if (not edge_occupied) and (random.random() < self.config.density):
                    block_len = random.choice([2, 3])
                    for i in range(block_len):
                        if i < self.width:
                            self.hazards[i] = True

            elif self.config.direction == -1:
                # Moving left: new logs enter on the RIGHT
                edge_occupied = self.hazards[-edge_span:].any()
                if (not edge_occupied) and (random.random() < self.config.density):
                    block_len = random.choice([2, 3])
                    for i in range(block_len):
                        idx = self.width - 1 - i
                        if idx >= 0:
                            self.hazards[idx] = True

            # Keep blocks intact: no random clearing here
            return

        # Road / rail: single hazards, light traffic
        spawn_prob = self.config.density
        if self.config.direction == 1:
            if random.random() < spawn_prob:
                self.hazards[0] = True
        elif self.config.direction == -1:
            if random.random() < spawn_prob:
                self.hazards[-1] = True

        # Occasionally clear cars/trains to create gaps
        clear_prob = 0.02
        for x in range(self.width):
            if self.hazards[x] and random.random() < clear_prob:
                self.hazards[x] = False


# ============================================================
# ENVIRONMENT
# ============================================================

class CrossyRoadEnv:
    """
    Crossy Road–style environment with:
    - rivers (2–3-wide logs),
    - roads (few cars),
    - rails (rare trains),
    - grass buffers,
    - bottom cutoff if you camp too long.
    """

    def __init__(
        self,
        width=9,
        height=15,
        forward_reward=1.0,
        death_penalty=-3.0,
        stay_penalty=-0.01,
        max_idle_steps_bottom=40,
        river_miss_extra_penalty=-10.0,
        river_log_bonus=3.0,
        river_ride_bonus=0.5,
        seed=None,
        easy_mode=False,
    ):
        self.width = width
        self.height = height
        self.forward_reward = forward_reward
        self.death_penalty = death_penalty
        self.stay_penalty = stay_penalty
        self.max_idle_steps_bottom = max_idle_steps_bottom
        self.river_miss_extra_penalty = river_miss_extra_penalty
        self.river_log_bonus = river_log_bonus
        self.river_ride_bonus = river_ride_bonus
        self.easy_mode = easy_mode

        self.rng = random.Random(seed)
        np.random.seed(seed)

        # Agent row is fixed near bottom; world scrolls
        self.agent_row = 1
        self.agent_start_row = self.agent_row

        self.reset()

    # ---------------------------
    # Core env methods
    # ---------------------------

    def reset(self):
        """Reset episode and return initial observation."""
        self.score = 0
        self.done = False
        self.steps_since_forward = 0

        # Agent starts in center
        self.agent_x = self.width // 2

        # Create lanes; bottom ones grass for safety
        self.lanes = deque(maxlen=self.height)
        for i in range(self.height):
            if i <= self.agent_row:
                lane = self._make_grass_lane()
            else:
                lane = self._sample_random_lane()
            self.lanes.append(lane)

        return self._get_obs()

    def _make_grass_lane(self):
        cfg = LaneConfig(
            lane_type=LANE_GRASS,
            direction=0,
            speed=0,
            density=0.0,
        )
        return Lane(self.width, cfg)

    def _sample_lane_type(self):
        """
        Sample lane type.
        - Always at least one GRASS between hazardous lanes.
        - Rivers relatively common, roads/trains relatively rare.
        """
        last_types = [lane.config.lane_type for lane in list(self.lanes)[-1:]] if len(self.lanes) > 0 else []

        # If previous lane was hazardous, force grass here
        if len(last_types) > 0 and last_types[-1] in (LANE_ROAD, LANE_RIVER, LANE_RAIL):
            return LANE_GRASS

        if self.easy_mode:
            # More grass and rivers, very few roads/trains
            types = [LANE_GRASS, LANE_RIVER, LANE_ROAD, LANE_RAIL]
            probs = [0.45,       0.35,       0.15,       0.05]
        else:
            types = [LANE_GRASS, LANE_RIVER, LANE_ROAD, LANE_RAIL]
            probs = [0.35,       0.40,       0.18,       0.07]

        return self.rng.choices(types, weights=probs, k=1)[0]

    def _sample_random_lane(self):
        lane_type = self._sample_lane_type()

        if lane_type == LANE_GRASS:
            return self._make_grass_lane()

        if lane_type == LANE_ROAD:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_ROAD,
                direction=direction,
                speed=1,
                density=0.05,   # few cars
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RIVER:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RIVER,
                direction=direction,
                speed=1,
                density=0.25,   # frequent 2–3-wide logs
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RAIL:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RAIL,
                direction=direction,
                speed=1,
                density=0.03,   # rare trains
            )
            return Lane(self.width, cfg)

        return self._make_grass_lane()

    def step(self, action):
        """
        action in {0: stay, 1: left, 2: right, 3: forward}
        returns obs, reward, done, info
        """
        if self.done:
            raise RuntimeError("Call reset() before calling step() on a finished episode.")

        reward = 0.0

        # --- Record previous lane info for log jump bonus ---
        prev_lane = self.lanes[self.agent_row]
        prev_lane_type = prev_lane.config.lane_type
        prev_x = self.agent_x

        # ---------- 1) Apply agent action ----------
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
            # Move "up": scroll world down
            reward += self.forward_reward
            self.score += 1
            self.steps_since_forward = 0

            self.lanes.popleft()
            self.lanes.append(self._sample_random_lane())
        else:
            self.steps_since_forward += 1

        # ---------- 2) Move all lanes ----------
        for lane in self.lanes:
            lane.step()

        # ---------- 3) Get new lane & hazards ----------
        current_lane = self.lanes[self.agent_row]
        lane_type = current_lane.config.lane_type
        hazards = current_lane.hazards

        # Bonus if you *just jumped* from grass to a log in a river
        just_jumped_onto_log = False
        if prev_lane_type == LANE_GRASS and lane_type == LANE_RIVER:
            if hazards[self.agent_x]:
                just_jumped_onto_log = True
                reward += self.river_log_bonus

        dead = False
        river_miss = False
        on_log_after = False

        # ---------- 4) River logic ----------
        if lane_type == LANE_RIVER:
            # If there's no log under you after movement -> water -> miss
            if not hazards[self.agent_x]:
                dead = True
                river_miss = True
            else:
                # You are on a log: ride with current
                on_log_after = True
                drift = current_lane.config.direction * current_lane.config.speed
                new_x = self.agent_x + drift

                if new_x < 0 or new_x >= self.width:
                    dead = True
                    river_miss = True
                else:
                    if not hazards[new_x]:
                        dead = True
                        river_miss = True
                    else:
                        self.agent_x = new_x

        # ---------- 5) Road / rail collisions ----------
        elif lane_type in (LANE_ROAD, LANE_RAIL):
            if hazards[self.agent_x]:
                dead = True

        # ---------- 6) Camping at bottom ----------
        if self.steps_since_forward > self.max_idle_steps_bottom and self.agent_row <= 2:
            dead = True

        # ---------- 7) Reward shaping for riding log ----------
        if (not dead) and (lane_type == LANE_RIVER) and on_log_after:
            reward += self.river_ride_bonus

        # ---------- 8) Finalize ----------
        if dead:
            reward += self.death_penalty
            if river_miss:
                reward += self.river_miss_extra_penalty
            self.done = True

        obs = self._get_obs()
        info = {"score": self.score}
        return obs, reward, self.done, info

    # ---------------------------
    # Observation
    # ---------------------------

    def _get_obs(self):
        """
        Returns array (H, W, 3):
        channel 0: lane type (0..3)/3
        channel 1: hazard/log presence
        channel 2: agent presence
        """
        obs = np.zeros((self.height, self.width, 3), dtype=np.float32)

        for row, lane in enumerate(self.lanes):
            lane_type = lane.config.lane_type
            obs[row, :, 0] = lane_type / 3.0
            obs[row, lane.hazards, 1] = 1.0

        obs[self.agent_row, self.agent_x, 2] = 1.0
        return obs

    # ---------------------------
    # ASCII debug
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
# REPLAY BUFFER
# ============================================================

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state.astype(np.float32), action, float(reward),
             next_state.astype(np.float32), float(done))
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


# ============================================================
# STATE FEATURIZATION (focus on current + next lane)
# ============================================================

def featurize_state(obs):
    """
    obs: (H, W, 3)
    Return features:
      - one-hot lane type at current row (4)
      - one-hot lane type at next row   (4)
      - hazards around agent (x-1,x,x+1) in current row (3)
      - hazards around agent (x-1,x,x+1) in next row    (3)
    Total: 14 dims.
    """
    H, W, _ = obs.shape

    # Find agent position from channel 2
    pos = np.argwhere(obs[:, :, 2] == 1.0)
    if len(pos) == 0:
        agent_row, agent_x = 1, W // 2
    else:
        agent_row, agent_x = pos[0]

    # Lane types: channel 0 * 3 -> {0,1,2,3}
    lane_types = (obs[:, :, 0] * 3.0).round().astype(int).clip(0, 3)
    current_lane_type = lane_types[agent_row, 0]
    next_row = min(agent_row + 1, H - 1)
    next_lane_type = lane_types[next_row, 0]

    def one_hot_lane(t):
        v = np.zeros(4, dtype=np.float32)
        v[int(t)] = 1.0
        return v

    cur_lane_oh = one_hot_lane(current_lane_type)
    next_lane_oh = one_hot_lane(next_lane_type)

    hazards = obs[:, :, 1]

    def window_feats(row):
        feats = []
        for dx in [-1, 0, 1]:
            x = agent_x + dx
            if 0 <= x < W:
                feats.append(hazards[row, x])
            else:
                feats.append(0.0)
        return np.array(feats, dtype=np.float32)

    cur_haz = window_feats(agent_row)
    next_haz = window_feats(next_row)

    feat = np.concatenate([cur_lane_oh, next_lane_oh, cur_haz, next_haz], axis=0)
    return feat  # (14,)


# ============================================================
# DQN NETWORK
# ============================================================

class DQN(nn.Module):
    def __init__(self, input_dim, num_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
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
        self.state_dim = 14  # from featurize_state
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

        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.total_steps = 0

    def epsilon(self):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-1.0 * self.total_steps / self.epsilon_decay)

    def select_action(self, state, eval_mode=False):
        feat = featurize_state(state)
        state_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(self.device)

        if eval_mode:
            with torch.no_grad():
                q_values = self.online_net(state_tensor)
                return int(torch.argmax(q_values, dim=1).item())

        eps = self.epsilon()
        self.total_steps += 1

        if random.random() < eps:
            return random.randrange(self.num_actions)
        else:
            with torch.no_grad():
                q_values = self.online_net(state_tensor)
                return int(torch.argmax(q_values, dim=1).item())

    def push_transition(self, s, a, r, ns, done):
        self.replay_buffer.push(s, a, r, ns, done)

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        feat_states = np.stack([featurize_state(s) for s in states], axis=0)
        feat_next_states = np.stack([featurize_state(ns) for ns in next_states], axis=0)

        states_t = torch.from_numpy(feat_states).float().to(self.device)
        next_states_t = torch.from_numpy(feat_next_states).float().to(self.device)
        actions_t = torch.from_numpy(actions).long().to(self.device)
        rewards_t = torch.from_numpy(rewards).float().to(self.device)
        dones_t = torch.from_numpy(dones).float().to(self.device)

        q_values = self.online_net(states_t)
        q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(1)[0]
            target = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = nn.MSELoss()(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
        self.optimizer.step()

        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()


# ============================================================
# TRAINING / EVAL
# ============================================================

def train_dqn(
    num_episodes=300,
    max_steps_per_episode=400,
    render_every=None,
):
    env = CrossyRoadEnv(
        width=9,
        height=15,
        seed=42,
        easy_mode=False,
        forward_reward=1.0,
        death_penalty=-3.0,
        stay_penalty=-0.01,
        max_idle_steps_bottom=40,
        river_miss_extra_penalty=-10.0,
        river_log_bonus=3.0,
        river_ride_bonus=0.5,
    )
    agent = DQNAgent(num_actions=len(ACTIONS), epsilon_decay=3000)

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
            agent.train_step()

            state = next_state
            ep_reward += reward

            if done:
                break

        episode_rewards.append(ep_reward)
        episode_scores.append(info["score"])

        avg_score_20 = np.mean(episode_scores[-20:]) if len(episode_scores) >= 20 else np.mean(episode_scores)
        print(
            f"Episode {ep+1}/{num_episodes} | "
            f"reward={ep_reward:.1f} | score={info['score']} | "
            f"avg_score(20)={avg_score_20:.2f} | eps={agent.epsilon():.3f}"
        )

    # Plot smoothed scores
    window = 20
    scores = np.array(episode_scores)
    if len(scores) >= window:
        scores_ma = np.convolve(scores, np.ones(window)/window, mode="valid")
        plt.figure()
        plt.plot(scores, alpha=0.3, label="Score")
        plt.plot(range(window-1, len(scores)), scores_ma, label="20-ep MA")
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.legend()
        plt.title("DQN Training Score")
        plt.savefig("training_scores_smooth.png")
        plt.close()

    return env, agent


def evaluate_agent(agent, env, episodes=50):
    scores = []
    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a = agent.select_action(s, eval_mode=True)
            s, r, done, info = env.step(a)
        scores.append(info["score"])
    print("Eval mean score:", np.mean(scores), "std:", np.std(scores))
    return scores


def evaluate_random_agent(env, episodes=50):
    scores = []
    for _ in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a = np.random.randint(0, len(ACTIONS))
            s, r, done, info = env.step(a)
        scores.append(info["score"])
    print("Random mean score:", np.mean(scores), "std:", np.std(scores))
    return scores


# ============================================================
# PYGAME GUI
# ============================================================

CELL_SIZE = 40
MARGIN = 2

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
            y = (height - 1 - row) * CELL_SIZE  # flip vertically for drawing

            rect = pygame.Rect(x + MARGIN, y + MARGIN,
                               CELL_SIZE - 2*MARGIN, CELL_SIZE - 2*MARGIN)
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

    hud_y = height * CELL_SIZE + 10
    score_text = font.render(f"Score: {env.score}", True, COLOR_TEXT)
    screen.blit(score_text, (10, hud_y))


def play_human():
    pygame.init()
    env = CrossyRoadEnv(width=9, height=15, seed=123)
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
        action = ACTION_STAY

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
        clock.tick(5)

        if done and keys[pygame.K_r]:
            state = env.reset()
            done = False


def watch_trained_agent(agent, episodes=5):
    pygame.init()
    env = CrossyRoadEnv(width=9, height=15, seed=999)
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

def watch_random_agent(episodes=5):
    pygame.init()
    env = CrossyRoadEnv(width=9, height=15, seed=777)  # you can change seed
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

            # 🎲 random action every step
            action = np.random.randint(0, len(ACTIONS))
            state, reward, done, info = env.step(action)

            draw_env(screen, env, font)
            pygame.display.flip()
            clock.tick(10)  # FPS for the recording

        # small pause between episodes so you see the reset
        pygame.time.delay(1000)



# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # 1) Train DQN
    env, agent = train_dqn(num_episodes=300)

    # 2) Evaluate trained vs random
    eval_env = CrossyRoadEnv(width=9, height=15, seed=123)
    print("=== Trained agent ===")
    evaluate_agent(agent, eval_env, episodes=50)

    print("=== Random agent ===")
    evaluate_random_agent(eval_env, episodes=50)

    # 3) Watch trained agent  or random agent(good for screen recording)
    watch_trained_agent(agent, episodes=5)
    
    # watch_random_agent(episodes=5)

    # 4) Or play yourself instead:
    # play_human()
