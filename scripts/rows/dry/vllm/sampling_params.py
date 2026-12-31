class StructuredOutputsParams:
    def __init__(self, json):
        self.json = json


class SamplingParams:
    def __init__(self, structured_outputs=None, **options):
        self.structured_outputs = structured_outputs
