"""What the car should look for. This is the only file to edit to add or switch on an object.

The trained model already knows every class in CLASSES. TARGETS decides which ones the car acts on.
To switch forklifts on later: set enabled=True below. No retraining, no other file to change.
"""
from dataclasses import dataclass

# Class order inside the trained model. Never reorder: only add at the end, then retrain.
CLASSES = ["pallet", "forklift"]


@dataclass(frozen=True)
class Target:
    min_conf: float          # lowest confidence (0 to 1) that counts as "seen"
    enabled: bool = True


TARGETS = {
    "pallet": Target(min_conf=0.50),
    # Off until it's been tested. It has about 200x fewer training examples than pallets, so expect it
    # to be weaker. Raised forks can also reach far in front of the truck, so give it a longer stopping
    # distance than a pallet when the car starts driving on this.
    "forklift": Target(min_conf=0.40, enabled=False),
}


def active_targets(targets=TARGETS):
    """{name: min_conf} for the objects that are switched on."""
    return {name: t.min_conf for name, t in targets.items() if t.enabled}
