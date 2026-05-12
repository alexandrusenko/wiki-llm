"""File system watcher for monitoring .sources directory for new files."""

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import get_config
from watchdog.events import FileSystemEvent, FileSystemEventHandler

if TYPE_CHECKING:
    from watchdog.observers.api import ObservedWatch

    from src.ingest.pipeline import IngestPipeline

logger = logging.getLogger(__name__)


class SourceEventHandler(FileSystemEventHandler):
    """Handles file system events for source file changes."""

    def __init__(self, pipeline: "IngestPipeline", loop: asyncio.AbstractEventLoop) -> None:
        """Initialize the event handler.

        Args:
            pipeline: The ingest pipeline to trigger on file events.
            loop: asyncio event loop for scheduling async processing.
        """
        self._pipeline = pipeline
        self._loop = loop
        self._processed_files: set[str] = set()

    def on_created(self, event: FileSystemEvent) -> None:
        """Handle file creation events.

        Args:
            event: watchdog file system event.
        """
        if event.is_directory:
            return

        file_path = Path(event.src_path)
        file_key = str(file_path.resolve())

        if file_key in self._processed_files:
            return

        self._processed_files.add(file_key)
        logger.info(f"New file detected: {file_path.name}")

        asyncio.run_coroutine_threadsafe(
            self._pipeline.process_file(file_path),
            self._loop,
        )

    def on_modified(self, event: FileSystemEvent) -> None:
        """Handle file modification events (ignored for new files)."""
        if event.is_directory:
            return
        file_path = Path(event.src_path)
        file_key = str(file_path.resolve())
        if file_key not in self._processed_files:
            self._processed_files.add(file_key)
            logger.info(f"Modified file detected: {file_path.name}")
            asyncio.run_coroutine_threadsafe(
                self._pipeline.process_file(file_path),
                self._loop,
            )


def _try_import_watchdog():
    """Attempt to import watchdog, return None if unavailable."""
    try:
        from watchdog.observers.api import ObservedWatch
        from watchdog.observers import Observer
        return Observer
    except ImportError:
        return None


WatchdogObserver = _try_import_watchdog()


class SourceWatcher:
    """File system watcher for monitoring sources directory."""

    def __init__(self, pipeline: "IngestPipeline", sources_dir: Path | None = None) -> None:
        """Initialize the source watcher.

        Args:
            pipeline: The ingest pipeline to trigger on file events.
            sources_dir: Directory to watch. Defaults to configured sources directory.
        """
        self._pipeline = pipeline
        config = get_config()
        self._sources_dir = sources_dir or config.directories.sources
        self._poll_interval = config.ingest.poll_interval_seconds
        self._observer: "ObservedWatch | None" = None
        self._running = False

    def _get_allowed_extensions(self) -> set[str]:
        """Get set of allowed file extensions from config."""
        return set(get_config().ingest.allowed_extensions)

    def _is_allowed_file(self, path: Path) -> bool:
        """Check if a file has an allowed extension."""
        return path.suffix.lower() in self._get_allowed_extensions()

    def start(self) -> None:
        """Start watching the sources directory for new files.

        Uses watchdog if available, otherwise falls back to polling.
        Blocks until stop() is called or interrupt signal received.
        """
        if not self._sources_dir.exists():
            logger.error(f"Sources directory does not exist: {self._sources_dir}")
            return

        self._running = True

        try:
            if WatchdogObserver is not None:
                self._start_watchdog()
            else:
                logger.warning("watchdog library not available, using polling fallback")
                self._start_polling()
        except (KeyboardInterrupt, asyncio.CancelledError):
            logger.info("Watcher shutdown requested")
        finally:
            self.stop()

    def _start_watchdog(self) -> None:
        """Start watchdog-based file observation."""
        loop = asyncio.get_running_loop()
        event_handler = SourceEventHandler(self._pipeline, loop)

        observer = WatchdogObserver()
        observer.schedule(event_handler, str(self._sources_dir), recursive=False)
        observer.start()
        self._observer = observer

        logger.info(f"Started watchdog observer on: {self._sources_dir}")

        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Watchdog observer interrupted")
        finally:
            observer.stop()
            observer.join(timeout=5)

    def _start_polling(self) -> None:
        """Start polling-based file observation as fallback."""
        loop = asyncio.get_running_loop()
        processed: set[str] = set()

        logger.info(f"Starting polling watcher (interval: {self._poll_interval}s)")

        while self._running:
            try:
                for ext in self._get_allowed_extensions():
                    for file_path in self._sources_dir.glob(f"*{ext}"):
                        if not file_path.is_file():
                            continue

                        file_key = str(file_path.resolve())
                        if file_key in processed:
                            continue

                        processed.add(file_key)
                        logger.info(f"Polling detected new file: {file_path.name}")

                        asyncio.run_coroutine_threadsafe(
                            self._pipeline.process_file(file_path),
                            loop,
                        )
            except Exception as e:
                logger.error(f"Error in polling loop: {e}")

            time.sleep(self._poll_interval)

    def stop(self) -> None:
        """Stop the file watcher."""
        self._running = False
        if self._observer is not None:
            self._observer.stop()
            self._observer = None
            logger.info("Watcher stopped")