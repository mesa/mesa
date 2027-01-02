"""Things with limited room, such as beds, chargers or parking spots.

Agents request a place in a Resource, and wait in its queue when it's full::

    class Car(Agent):
        def arrive(self):
            self.claim = self.model.chargers.request(self, self.charge)

        def charge(self):
            self.model.schedule_event(self.claim.release, after=30)

    model.chargers = Resource(model, capacity=2)
"""

from __future__ import annotations

from bisect import insort
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mesa import Agent, Model
    from mesa.time import Event

__all__ = ["Claim", "Resource"]


class Resource:
    """A number of places that agents can claim, and a queue for when they're all taken.

    Attributes:
        queue: The claims that are waiting, in the order in which they get a place.
        granted: The claims that have a place.
        waits: How long each claim waited and whether it got a place, as
            ``(time, granted)``. Added when the claim leaves the queue, so claims
            that are still waiting aren't included.
    """

    def __init__(self, model: Model, capacity: int = 1) -> None:
        """Create a resource.

        Args:
            model: The model it belongs to
            capacity: The number of places
        """
        self.model = model
        self.queue: list[Claim] = []
        self.granted: list[Claim] = []
        self.waits: list[tuple[float, bool]] = []
        self.capacity = capacity
        model._register_agent_removal_callback(self._release_all)

    @property
    def capacity(self) -> int:
        """The number of places.

        Raising it lets waiting agents in. When lowered, agents keep the place they
        have, and nobody gets a new one until enough places are released.
        """
        return self._capacity

    @capacity.setter
    def capacity(self, capacity: int) -> None:
        if not capacity >= 0:
            raise ValueError(f"capacity must be 0 or more, got {capacity}")
        self._capacity = capacity
        self._grant()

    def request(
        self, agent: Agent, callback: Callable[[], None], *, priority: float = 0
    ) -> Claim:
        """Claim a place for an agent, now or as soon as there is one.

        The callback runs as an event at the time the agent gets its place, so never
        before this method has returned.

        Args:
            agent: The agent that needs the place. When it's removed from the model,
                its claims are released
            callback: Called without arguments when the agent has its place
            priority: Claims with a higher priority go first. Claims with the same
                priority go in the order in which they were made

        Returns:
            The claim, to release the place or leave the queue

        Raises:
            ValueError: If the agent isn't in the model
            RuntimeError: If the model has been stopped
        """
        self.model._check_not_stopped()
        if agent not in self.model.agents:
            raise ValueError(f"Agent {agent.unique_id} is not in the model")
        claim = Claim(self, agent, callback, priority)
        insort(self.queue, claim, key=lambda other: -other.priority)
        self._grant()
        return claim

    def _grant(self) -> None:
        """Give free places to the first claims in the queue."""
        # On a stopped model the callbacks would never run
        while (
            self.queue and len(self.granted) < self.capacity and not self.model.stopped
        ):
            claim = self.queue.pop(0)
            self.granted.append(claim)
            self.waits.append((self.model.time - claim.requested_at, True))
            claim._event = self.model.schedule_event(claim._start, after=0)

    def _release_all(self, agent: Agent) -> None:
        """Release the claims of a removed agent."""
        # The queue first, or a released place could go to the same agent
        for claim in self.queue + self.granted:
            if claim.agent is agent:
                claim.release()


class Claim:
    """A place in a resource, or in its queue. Made by ``Resource.request``."""

    def __init__(
        self,
        resource: Resource,
        agent: Agent,
        callback: Callable[[], None],
        priority: float,
    ) -> None:
        """Create a claim; use ``Resource.request`` instead."""
        self.resource = resource
        self.agent = agent
        self.priority = priority
        self.requested_at = resource.model.time
        self._callback = callback
        self._event: Event | None = None  # calls _start, while that has yet to run

    def release(self) -> bool:
        """Give up the place, or leave the queue. Return False if already released."""
        resource = self.resource
        if self in resource.granted:
            resource.granted.remove(self)
            if self._event is not None:
                self._event.cancel()
        elif self in resource.queue:
            resource.queue.remove(self)
            resource.waits.append((resource.model.time - self.requested_at, False))
        else:
            return False
        resource._grant()
        return True

    def _start(self) -> None:
        self._event = None
        self._callback()
