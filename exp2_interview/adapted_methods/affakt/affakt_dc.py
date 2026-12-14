class DC:
    """Isomorphic to the official data.utils.DataCollection (standalone module for DataLoader spawn pickling)"""
    def __init__(self, visual, audio, label):
        self.visual, self.audio, self.label = visual, audio, label
