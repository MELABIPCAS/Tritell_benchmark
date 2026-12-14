class DC:
    """与官方 data.utils.DataCollection 同构（独立模块以便 DataLoader spawn  pickle）"""
    def __init__(self, visual, audio, label):
        self.visual, self.audio, self.label = visual, audio, label
