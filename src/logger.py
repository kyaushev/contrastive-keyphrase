import logging
import os
import sys
from logging import Logger, FileHandler, StreamHandler, Formatter
from typing import Optional, List

class FileLogger:
    """
    Centralized logging system with file and console output,
    allowing re-initialization for different experiments.

    The logger can be re-initialized with a new experiment_name.
    When re-initialized, it closes previous file handlers and sets up
    new ones for the new experiment log file.

    Args:
        experiment_name (str): Identifier for the log file name. This name is
                               used to create a .log file in the 'logs' directory.
        log_level_console (int): Logging level for console output (e.g., logging.INFO).
        log_level_file (int): Logging level for file output (e.g., logging.DEBUG).
    """

    _logger_instance: Optional[Logger] = None
    _current_experiment_name: Optional[str] = None
    _file_handler: Optional[FileHandler] = None # Keep a reference to the file handler to close it

    # Store a list of all handlers to remove them properly
    _console_handlers: List[StreamHandler] = []


    def __init__(self, experiment_name: str,
                 log_level_console: int = logging.INFO,
                 log_level_file: int = logging.DEBUG) -> None:
        """
        Configures or re-configures logging handlers and formatters
        for the given experiment_name.
        """
        # If logger already exists and experiment name is different, reconfigure.
        if FileLogger._logger_instance and FileLogger._current_experiment_name != experiment_name:
            self.get_logger().info(
                f"Reconfiguring logger from experiment '{FileLogger._current_experiment_name}' "
                f"to '{experiment_name}'."
            )
            self._reset_handlers() # Close and remove old handlers

        # If this is the first init or a re-init for a new experiment
        if FileLogger._logger_instance is None or FileLogger._current_experiment_name != experiment_name:
            FileLogger._current_experiment_name = experiment_name

            # Create or get the main logger instance
            if FileLogger._logger_instance is None:
                FileLogger._logger_instance = logging.getLogger("KeyphrasePipelineLogger")
                FileLogger._logger_instance.propagate = False # Prevent root logger passthrough
                self._suppress_external_loggers() # Suppress only once on first logger creation

            # Set overall level for the logger itself (captures all from this level)
            # This should be the lower of file or console level to capture all necessary messages
            FileLogger._logger_instance.setLevel(min(log_level_file, log_level_console))

            # Create logs directory if it doesn't exist
            log_dir = "logs"
            os.makedirs(log_dir, exist_ok=True)
            log_file_path = os.path.join(log_dir, f"{experiment_name}.log")

            # Common formatter
            formatter = Formatter(
                "%(asctime)s [%(levelname)-8s] [%(name)s] %(module)s:%(lineno)d - %(message)s",
                "%Y-%m-%d %H:%M:%S",
            )

            # File handler
            FileLogger._file_handler = FileHandler(log_file_path, mode="a") # Append mode
            FileLogger._file_handler.setLevel(log_level_file)
            FileLogger._file_handler.setFormatter(formatter)
            FileLogger._logger_instance.addHandler(FileLogger._file_handler)

            # Console handler (always create a new one for re-init scenarios)
            # Note: This logic assumes you want a fresh console handler setup each time.
            # If you want to keep one console handler across experiments, this needs adjustment.
            console_handler = StreamHandler(sys.stdout)
            console_handler.setLevel(log_level_console)
            console_handler.setFormatter(formatter)
            FileLogger._logger_instance.addHandler(console_handler)
            FileLogger._console_handlers.append(console_handler) # Keep track for removal

            self.get_logger().info(
                f"Logger configured for experiment '{experiment_name}'. Logging to console and file: {log_file_path}"
            )

    @classmethod
    def _reset_handlers(cls) -> None:
        """
        Closes and removes existing file and console handlers from the logger instance.
        """
        if cls._logger_instance:
            logger = cls._logger_instance
            if cls._file_handler:
                logger.debug(f"Closing and removing old file handler for '{cls._current_experiment_name}'.")
                cls._file_handler.close()
                logger.removeHandler(cls._file_handler)
                cls._file_handler = None

            # Remove all tracked console handlers
            # This is important if __init__ adds a new console handler each time
            for ch in list(cls._console_handlers): # Iterate over a copy
                logger.debug("Removing old console handler.")
                ch.close() # StreamHandler for stdout doesn't strictly need close, but good practice
                logger.removeHandler(ch)
            cls._console_handlers.clear()


    @staticmethod
    def _suppress_external_loggers() -> None:
        """Sets logging level for noisy third-party libraries to WARNING or CRITICAL."""
        # This should ideally be called only once when the application starts.
        # If FileLogger can be instantiated multiple times creating *different* base loggers,
        # this might need adjustment, but for a single base logger name, it's fine.
        external_loggers_to_suppress = {
            "transformers": logging.WARNING,
            "huggingface_hub": logging.WARNING,
            "nltk": logging.WARNING,
            "pymorphy3": logging.CRITICAL,
            "urllib3": logging.WARNING,
            "fsspec": logging.WARNING,
            "datasets": logging.WARNING,
            "pandas": logging.WARNING,
            "h5py": logging.WARNING,
            "asyncio": logging.WARNING,
        }
        # Get a temporary logger to log suppression info if main logger isn't ready
        temp_logger_for_suppression = logging.getLogger("FileLoggerSetup")
        if not temp_logger_for_suppression.hasHandlers():
            temp_handler = logging.StreamHandler(sys.stdout)
            temp_handler.setFormatter(logging.Formatter('%(asctime)s [SUPPRESSION] %(message)s'))
            temp_logger_for_suppression.addHandler(temp_handler)
            temp_logger_for_suppression.setLevel(logging.INFO)

        temp_logger_for_suppression.info("Suppressing verbose external loggers.")
        for logger_name, level in external_loggers_to_suppress.items():
            logging.getLogger(logger_name).setLevel(level)

    @classmethod
    def get_logger(cls) -> Logger:
        """
        Retrieves the configured logger instance.

        Returns:
            Logger: The globally configured logger instance.

        Raises:
            RuntimeError: If the logger has not been initialized by
                                calling the constructor `FileLogger(experiment_name)` first.
        """
        if cls._logger_instance is None:
            # This situation implies FileLogger() was not called.
            # Default initialization for safety, or raise error.
            # For now, let's raise an error to enforce explicit initialization.
            raise RuntimeError(
                "Logger not initialized. Call `FileLogger('your_experiment_name')` first."
            )
        return cls._logger_instance

    @classmethod
    def shutdown(cls) -> None:
        """
        Properly closes all handlers and performs cleanup.
        Should be called at the end of the application or experiment loop.
        """
        if cls._logger_instance:
            cls.get_logger().info("Shutting down logger...")
            cls._reset_handlers()

    @classmethod
    def is_inited(cls):
        return FileLogger._logger_instance is not None