import numpy as np
import random
from collections import deque
from dataclasses import dataclass

# Lane type encoding
LANE_GRASS = 0
LANE_ROAD  = 1
LANE_RIVER = 2
LANE_RAIL  = 3

ACTION_STAY    = 0
ACTION_LEFT    = 1
ACTION_RIGHT   = 2
ACTION_FORWARD = 3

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
        # This keeps the lane from saturating
        clear_prob = 0.02
        for x in range(self.width):
            if self.hazards[x] and random.random() < clear_prob:
                self.hazards[x] = False


class CrossyRoadEnv:
    """
    A lightweight Crossy Road–style environment.

    - Grid width = W, visible height = H.
    - Agent row is fixed near the bottom; "forward" scrolls the world down
      (equivalent to the agent moving up one lane).
    - Lanes are procedurally generated and stored in a deque.
    """

    def __init__(
        self,
        width=9,
        height=15,
        forward_reward=1.0,
        death_penalty=-100.0,
        stay_penalty=-0.1,
        seed=None,
    ):
        self.width = width
        self.height = height
        self.forward_reward = forward_reward
        self.death_penalty = death_penalty
        self.stay_penalty = stay_penalty

        self.rng = random.Random(seed)
        np.random.seed(seed)

        # Agent row (fixed index in the visible window)
        self.agent_row = 2  # 0 = bottom
        self.reset()

    # ---------------------------
    # Environment core
    # ---------------------------

    def reset(self):
        """Reset episode and return initial observation."""
        self.score = 0
        self.done = False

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
        elif action == ACTION_RIGHT:
            if self.agent_x < self.width - 1:
                self.agent_x += 1
        elif action == ACTION_STAY:
            reward += self.stay_penalty
        elif action == ACTION_FORWARD:
            # "Forward" means environment scrolls down one lane.
            reward += self.forward_reward
            self.score += 1
            # Drop bottom lane, add a new one at the top
            self.lanes.popleft()
            self.lanes.append(self._sample_random_lane())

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
        """
        Randomly sample lane type and config.
        You can tweak these probabilities and parameters
        to control difficulty.
        """
        # Basic probabilities (can tune)
        # Grass is safe; roads/rivers/rail are hazardous.
        lane_type = self._sample_lane_type()

        if lane_type == LANE_GRASS:
            return self._make_grass_lane()

        if lane_type == LANE_ROAD:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_ROAD,
                direction=direction,
                speed=1,
                density=0.2,   # how many cars
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RIVER:
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RIVER,
                direction=direction,
                speed=1,
                density=0.25,  # how many logs
            )
            return Lane(self.width, cfg)

        if lane_type == LANE_RAIL:
            # Trains: sparse but dangerous; treat like fast cars.
            direction = self.rng.choice([-1, 1])
            cfg = LaneConfig(
                lane_type=LANE_RAIL,
                direction=direction,
                speed=1,       # you could set >1 to simulate faster trains
                density=0.15,
            )
            return Lane(self.width, cfg)

        # Fallback to grass if something weird happens
        return self._make_grass_lane()

    def _sample_lane_type(self):
        """
        Sample lane type with some simple logic:
        - Avoid too many rivers/roads in a row.
        - Rough probabilities: grass:road:river:rail ~ 0.2, 0.4, 0.3, 0.1
        """
        # Get last few lane types to avoid absurd streaks
        last_types = [lane.config.lane_type for lane in list(self.lanes)[-3:]] if len(self.lanes) > 0 else []

        # Base weights
        types = [LANE_GRASS, LANE_ROAD, LANE_RIVER, LANE_RAIL]
        probs = np.array([0.2, 0.4, 0.3, 0.1], dtype=float)

        # If too many rivers recently, down-weight river
        if last_types.count(LANE_RIVER) >= 2:
            probs[types.index(LANE_RIVER)] *= 0.1
        # If too many roads recently, down-weight road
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
            # lane type channel
            obs[row, :, 0] = lane_type / 3.0
            # hazards/logs
            obs[row, lane.hazards, 1] = 1.0

        # agent channel
        obs[self.agent_row, self.agent_x, 2] = 1.0

        return obs

    # ---------------------------
    # Utility
    # ---------------------------

    def render_ascii(self):
        """
        Simple ASCII render for debugging in terminal.
        G = grass
        R = road
        V = river
        T = rail
        x = hazard/car/train
        o = log on river
        A = agent
        """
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

if __name__ == "__main__":
    env = CrossyRoadEnv(width=9, height=15, seed=42)
    obs = env.reset()
    done = False

    for t in range(50):
        env.render_ascii()
        # random action just to test
        action = np.random.randint(0, 4)
        obs, reward, done, info = env.step(action)
        print(f"t={t}, action={action}, reward={reward}, done={done}, info={info}")
        input("Press Enter for next step...")
        if done:
            print("Episode finished. Resetting.\n")
            obs = env.reset()
            done = False

