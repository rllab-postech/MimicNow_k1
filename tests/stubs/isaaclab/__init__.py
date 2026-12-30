"""Stand-in for Isaac Lab in tests on computers without it (PYTHONPATH=tests/stubs): mimicnow/robot.py only describes the robot with its classes."""


class Anything:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def __class_getitem__(cls, item):
        return cls


Anything.InitialStateCfg = Anything
