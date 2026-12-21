"""Every error leaves the API in one shape: {"error": {"code", "message"}}."""


class ApiError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
