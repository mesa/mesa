"""Agents for the Tram Route Model."""

import math

from mesa import Agent, Model


class Tram(Agent):
    """Travel between stations with constant acceleration in each phase."""

    def __init__(
        self,
        model: Model,
        route: list[float],
        cruise_speed: float = 15.0,
        acceleration_rate: float = 2.0,
        deceleration_rate: float = 3.0,
        dwell_time: float = 5.0,
    ) -> None:
        """Create a new tram.

        Args:
            model (Model): The model instance that contains the tram.
            route (list[float]): Ordered station positions, in meters, to visit.
                Must contain at least a starting position and one destination.
            cruise_speed (float, optional): Target speed once accelerating
                finishes, m/s. Defaults to 15.0.
            acceleration_rate (float, optional): Acceleration while departing
                a station, m/s^2. Defaults to 2.0.
            deceleration_rate (float, optional): Deceleration while braking
                into a station, m/s^2. Defaults to 3.0.
            dwell_time (float, optional): Time spent stopped at each station
                before departing for the next one, seconds. Defaults to 5.0.

        Raises:
            ValueError: If route has fewer than two stops.
        """
        super().__init__(model)

        if len(route) < 2:
            raise ValueError("route must contain at least a start and one destination")

        self.route = route
        self.acceleration_rate = acceleration_rate
        self.deceleration_rate = deceleration_rate
        self.dwell_time = dwell_time
        self._segment_index = 1

        self.cruise_speed = cruise_speed
        self._position = float(route[0])
        self._speed = 0.0
        self._since = model.time
        self.acceleration = 0.0

    @property
    def speed(self) -> float:
        """Speed in metres per second at the current model time."""
        return self._speed + self.acceleration * (self.model.time - self._since)

    @property
    def position(self) -> float:
        """Distance along the route in metres at the current model time."""
        elapsed = self.model.time - self._since
        return self._position + (self._speed + self.speed) * elapsed / 2

    def _change_acceleration(self, acceleration: float) -> None:
        self._position, self._speed = self.position, self.speed
        self._since = self.model.time
        self.acceleration = float(acceleration)

    @property
    def next_station(self) -> float:
        """Position of the station this tram is currently travelling towards.

        Returns:
            float: The target station's position, in meters.
        """
        return self.route[self._segment_index]

    @property
    def route_complete(self) -> bool:
        """Whether the tram has visited every station on its route.

        Returns:
            bool: True once the final station has been reached.
        """
        return self._segment_index >= len(self.route)

    def peak_speed(self) -> float:
        """Highest speed the tram can reach before it must brake for the next stop.

        On a long segment this is the cruise speed. On a short one the tram runs
        out of room first and the profile is triangular: it accelerates to
        v = sqrt(2d / (1/a + 1/b)) and brakes from there, never coasting.

        Returns:
            float: The peak speed for this segment, in meters per second.
        """
        distance = self.next_station - self.position
        triangular = math.sqrt(
            2.0
            * distance
            / (1.0 / self.acceleration_rate + 1.0 / self.deceleration_rate)
        )
        return min(self.cruise_speed, triangular)

    def braking_distance(self) -> float:
        """Distance needed to decelerate to a stop from this segment's peak speed.

        Returns:
            float: The braking distance, in meters.
        """
        return self.peak_speed() ** 2 / (2.0 * self.deceleration_rate)

    def depart(self) -> None:
        """Accelerate towards the next station."""
        peak = self.peak_speed()
        accelerate_for = peak / self.acceleration_rate
        brake_for = peak / self.deceleration_rate
        distance = self.next_station - self.position
        coast_for = distance / peak - (accelerate_for + brake_for) / 2

        self._change_acceleration(self.acceleration_rate)
        if peak == self.cruise_speed and coast_for > 0:
            self.model.schedule_event(self.start_coasting, after=accelerate_for)
        else:
            coast_for = 0.0
        self.model.schedule_event(self.brake, after=accelerate_for + coast_for)
        self.model.schedule_event(
            self.arrive_at_station, after=accelerate_for + coast_for + brake_for
        )

    def start_coasting(self) -> None:
        """Hold the cruise speed."""
        self._change_acceleration(0.0)

    def brake(self) -> None:
        """Decelerate to a stop at the next station."""
        self._change_acceleration(-self.deceleration_rate)

    def arrive_at_station(self) -> None:
        """Stop at the station and schedule the next departure."""
        self._position = float(self.next_station)
        self._speed = self.acceleration = 0.0
        self._since = self.model.time
        self._segment_index += 1

        if self.route_complete:
            return

        self.model.schedule_event(self.depart, after=self.dwell_time)
