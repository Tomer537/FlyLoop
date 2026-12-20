"""Deterministic, simulation-only behavior selection for the habitat demo."""
import math


class HabitatPolicy:
    """Select a behavior; the scene supplies sensed distances and flight state.

    Distances are in millimeters, durations in seconds. Threat sensing uses
    hysteresis so a persistent or noisy stimulus cannot repeatedly launch the
    fly. No learned neural output or physics is simulated by this class.
    """

    def __init__(
        self,
        dt: float,
        *,
        food_radius: float = 1.0,
        threat_radius: float = 2.5,
        feed_seconds: float = .65,
        groom_seconds: float = .9,
        launch_timeout: float = 1.0,
        threat_release_factor: float = 1.25,
    ):
        for name, value in {
            "dt": dt, "food_radius": food_radius, "threat_radius": threat_radius,
            "feed_seconds": feed_seconds, "groom_seconds": groom_seconds,
            "launch_timeout": launch_timeout,
        }.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(threat_release_factor) or threat_release_factor <= 1:
            raise ValueError("threat_release_factor must be finite and greater than 1.")
        self.food_radius = food_radius
        self.threat_radius = threat_radius
        self.threat_release_radius = threat_radius * threat_release_factor
        self.feed_ticks = max(1, math.ceil(feed_seconds / dt - 1e-12))
        self.groom_ticks = max(1, math.ceil(groom_seconds / dt - 1e-12))
        self.launch_ticks = max(1, math.ceil(launch_timeout / dt - 1e-12))
        self.state = "seek"
        self._ticks = 0
        self._threat_active = False
        self._saw_airborne = False
        self._ate_here = False

    def _enter(self, state: str) -> str:
        self.state, self._ticks = state, 0
        return state

    def cancel_escape(self) -> None:
        """Abort an unlaunched escape without rearming its active stimulus."""
        if self.state == "escape" and not self._saw_airborne:
            self._enter("seek")

    def step(
        self, *, food_distance: float, threat_distance: float | None = None,
        airborne: bool = False,
    ) -> str:
        """Advance one tick; infinite distance is equivalent to absent stimulus."""
        if math.isnan(food_distance) or food_distance < 0:
            raise ValueError("food_distance must be nonnegative.")
        if threat_distance is not None and (math.isnan(threat_distance) or threat_distance < 0):
            raise ValueError("threat_distance must be nonnegative.")
        self._ticks += 1
        stimulus = math.inf if threat_distance is None else threat_distance
        new_threat = not self._threat_active and stimulus <= self.threat_radius
        if new_threat:
            self._threat_active = True
        elif stimulus > self.threat_release_radius:
            self._threat_active = False

        near_food = food_distance <= self.food_radius * (1.15 if self.state in {"feed", "groom", "rest"} else 1.)
        if not near_food:
            self._ate_here = False

        if airborne:
            self._saw_airborne = True
            return self.state if self.state == "escape" else self._enter("escape")

        if self.state == "escape":
            if not self._saw_airborne and self._ticks < self.launch_ticks:
                return self.state
            self._saw_airborne = False
            # A pulse detected while already escaping is consumed, not queued.
            self._enter("seek")
        elif new_threat:
            return self._enter("escape")

        if self.state == "groom":
            return self.state if self._ticks < self.groom_ticks else self._enter("rest")
        if not near_food:
            return self.state if self.state == "seek" else self._enter("seek")
        if self._ate_here:
            return self.state if self.state == "rest" else self._enter("rest")
        if self.state != "feed":
            return self._enter("feed")
        if self._ticks >= self.feed_ticks:
            self._ate_here = True
            return self._enter("groom")
        return self.state
