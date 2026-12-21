# -*- coding: utf-8 -*-
"""Grading runner for executing evaluators on datasets and computing results.

This module provides functionality to run multiple evaluators on datasets and
collect their results. It supports concurrent execution of evaluators and
organizes results by sample for further analysis.

Classes:
    RunnerResult: Result container for grading runs.
    GradingRunner: Main runner class for executing evaluators.
"""

import asyncio
import copy
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, Iterable, List, Tuple, Union

from loguru import logger
from tqdm.asyncio import tqdm_asyncio

from openjudge.graders.base_grader import BaseGrader
from openjudge.graders.schema import GraderError, GraderResult
from openjudge.runner.aggregator.base_aggregator import BaseAggregator
from openjudge.runner.base_runner import BaseRunner, RunnerResult
from openjudge.runner.resource_executor.base_resource_executor import (
    BaseResourceExecutor,
)
from openjudge.runner.resource_executor.semaphore_resource_executor import (
    SemaphoreResourceExecutor,
)
from openjudge.utils.concurrency import _gather_with_cleanup
from openjudge.utils.mapping import parse_data_with_mapper
from openjudge.utils.timer import TimingCollector

_BATCH_PROGRESS_RUNNERS: ContextVar[tuple[Any, ...]] = ContextVar("batch_progress_runners", default=())


async def _gather_grading_tasks(
    coroutines: Iterable[Coroutine[Any, Any, Any]],
    show_progress: bool,
    description: str,
    *,
    total: int | None = None,
    worker_limit: int | None = None,
) -> List[Any]:
    """Collect results in input order and drain owned tasks if the run fails or is cancelled.

    Args:
        coroutines: Grading or dataset operations owned by this run.
        show_progress: Whether to display completed operation counts.
        description: Label for the progress bar.
        total: Number of operations, so a lazy iterable can stay lazy.
        worker_limit: Cap on workers that draw operations from the iterable.

    Returns:
        Results in the same order as the input operations.
    """
    if total is None:
        coroutines = tuple(coroutines)
        total = len(coroutines)
    with tqdm_asyncio(total=total, desc=description, disable=not show_progress) as progress:
        if worker_limit is None:
            return await _gather_with_cleanup(*coroutines, on_complete=progress.update if show_progress else None)

        results: List[Any] = [None] * total
        queued = enumerate(coroutines)
        stopping = asyncio.Event()

        async def grade_next() -> None:
            for index, coroutine in queued:
                # Match eager scheduling's fresh task context for each sample.
                results[index] = await asyncio.create_task(coroutine)
                # A sample may handle cancellation and still return a result.
                if stopping.is_set():
                    return
                if show_progress:
                    progress.update()

        await _gather_with_cleanup(
            *(grade_next() for _ in range(min(total, worker_limit))),
            on_abort=stopping.set,
        )
        return results


@dataclass
class GraderConfig:
    """Configuration for a grader including the grader instance and data mapper.

    This data class defines the structure for grader configurations used by the
    GradingRunner. It specifies the grader to use and an optional mapper to
    transform input data before passing it to the grader.

    Attributes:
        grader (Grader): The grader instance to use for evaluation.
        mapper (Dict[str, str] | Callable | None): Optional mapper to transform
            input data before evaluation. Can be a dictionary mapping or a callable.

    Example:
        >>> # Simple initialization with just a grader
        >>> config = GraderConfig(grader=SomeGrader())
        >>>
        >>> # Initialization with grader and dictionary mapper
        >>> config = GraderConfig(
        ...     grader=SomeGrader(),
        ...     mapper={"input": "query", "output": "answer"}
        ... )
        >>>
        >>> # Initialization with grader and callable mapper
        >>> def custom_mapper(data):
        ...     return {"query": data["question"], "answer": data["response"]}
        >>> config = GraderConfig(
        ...     grader=SomeGrader(),
        ...     mapper=custom_mapper
        ... )
        >>>
        >>> # Using the create classmethod
        >>> config = GraderConfig.create(SomeGrader())
        >>> config = GraderConfig.create((SomeGrader(), {"input": "query"}))
        >>> config = GraderConfig.create({"grader": SomeGrader()})
    """

    grader: BaseGrader
    mapper: Dict[str, str] | Callable | None = None

    @classmethod
    def create(
        cls,
        config: dict | Tuple[BaseGrader, Dict[str, str] | Callable | None] | BaseGrader | "GraderConfig",
    ):
        """Create a GraderConfig from various input formats.

        This factory method provides flexibility in how a GraderConfig can be created,
        accepting either a GraderConfig object, BaseGrader instance, tuple of grader and mapper,
        or a dictionary representation.

        Args:
            config: Can be one of:
                - Existing GraderConfig object (returned as-is)
                - BaseGrader instance (wrapped in new GraderConfig)
                - Tuple of (grader, mapper) where mapper maps data fields to grader inputs
                - Dictionary representation of a GraderConfig

        Returns:
            GraderConfig: A properly configured GraderConfig instance

        Raises:
            ValueError: If config is not one of the accepted types
        """
        if isinstance(config, cls):
            return config
        elif isinstance(config, BaseGrader):
            return GraderConfig(config)
        elif isinstance(config, tuple):
            return GraderConfig(*config)
        elif isinstance(config, dict):
            return GraderConfig(**config)
        else:
            raise ValueError("Invalid config type")


class GradingRunner(BaseRunner):
    """Runner for executing evaluators on datasets concurrently.

    This class provides functionality to run multiple evaluators on datasets with
    concurrent execution. It organizes results by grader, making it easy to analyze
    how each grader scored all samples.

    The runner supports data mapping to transform input data before passing it to
    evaluators, and concurrency control to limit the number of simultaneous operations.

    Attributes:
        grader_configs (List[GraderConfig]): Configurations for the graders to run.
        max_concurrency (int): Maximum number of concurrent operations.

    Example:
        >>> # Simple usage with just graders
        >>> grader_configs = [
        ...     GraderConfig(grader=AccuracyGrader())
        ... ]
        >>> runner = GradingRunner(grader_configs=grader_configs, max_concurrency=10)
        >>>
        >>> # Usage with data mappers
        >>> grader_configs = [
        ...     GraderConfig(
        ...         grader=AccuracyGrader(),
        ...         mapper={"q": "query", "a": "answer"}
        ...     )
        ... ]
        >>> runner = GradingRunner(grader_configs=grader_configs, max_concurrency=5)
        >>>
        >>> # Run evaluation on data
        >>> data = [{"query": "What is 2+2?", "answer": "4"}]
        >>> result = await runner.arun(data)
        >>>
        >>> # Access results
        >>> for grader_name, grader_results in result.items():
        ...     print(f"{grader_name} results:")
        ...     for i, grader_result in enumerate(grader_results):
        ...         print(f"  Sample {i}: {grader_result}")
    """

    def __init__(
        self,
        grader_configs: Dict[str, GraderConfig | BaseGrader | Tuple[BaseGrader, Dict[str, str] | Callable | None]],
        max_concurrency: int = 32,
        aggregators: Union[BaseAggregator, Callable, List[Union[BaseAggregator, Callable]], None] = None,
        show_progress: bool = True,
        executor: BaseResourceExecutor | None = None,
        enable_timing: bool = False,
        timing_collector: TimingCollector | None = None,
    ) -> None:
        """Initialize the grading runner.

        Args:
            grader_configs: Dictionary of grader configurations where keys are grader names
                and values are either GraderConfig instances, BaseGrader instances, tuples of
                (BaseGrader, mapper) or dictionaries with grader and mapper keys.
            max_concurrency: Maximum number of concurrent operations. Defaults to 32.
                Controls how many evaluations can run simultaneously to manage resource usage.
            aggregators: Optional aggregator or list of aggregators to combine results
                from multiple graders.
            show_progress: Whether to display a progress bar during execution. Defaults to True.
            executor: Optional execution resource to manage task execution.
                       Defaults to LocalController if not provided.
            enable_timing: Whether to collect latency metrics for the grading workflow.
                Defaults to False.
            timing_collector: Optional collector for storing timing records. When not
                provided and ``enable_timing=True``, a collector is created automatically.

        Example:
            >>> # Initialize with multiple graders
            >>> configs = {
            ...     "accuracy": AccuracyGrader(),
            ...     "relevance": (RelevanceGrader(), {"q": "query", "a": "answer"})
            ... }
            >>> runner = GradingRunner(grader_configs=configs, max_concurrency=10)
        """
        self.grader_configs = {name: GraderConfig.create(config) for name, config in grader_configs.items()}
        self.max_concurrency = max_concurrency
        self.show_progress = show_progress
        self.executor = executor or SemaphoreResourceExecutor(max_concurrency)
        self._worker_limit = max_concurrency if executor is None else None
        self.enable_timing = enable_timing or timing_collector is not None
        self.timing_collector = timing_collector or (TimingCollector() if self.enable_timing else None)

        # Handle aggregators
        if not aggregators:
            self.aggregators = []
        elif isinstance(aggregators, BaseAggregator) or callable(aggregators):
            self.aggregators = [aggregators]
        else:
            self.aggregators = aggregators

    @property
    def show_progress(self) -> bool:
        """Whether progress is enabled in the current run's context."""
        return self._show_progress and not any(runner is self for runner in _BATCH_PROGRESS_RUNNERS.get())

    @show_progress.setter
    def show_progress(self, enabled: bool) -> None:
        self._show_progress = enabled

    @classmethod
    async def _arun(
        cls,
        data: dict,
        grader: BaseGrader,
        mapper: Dict[str, str] | Callable | None,
        executor: BaseResourceExecutor,
        timing_collector: TimingCollector | None = None,
        timing_metadata: dict[str, Any] | None = None,
    ) -> GraderResult:
        """Run a single evaluation asynchronously.

        This internal method runs a single evaluation.
        It handles exceptions that may occur during evaluation and wraps them in a GraderError.

        Args:
            data: Input data for the evaluation. This is typically a dictionary containing
                the fields needed by the grader (e.g., 'query', 'answer', 'context').
            grader: Grader instance to use for the evaluation. Must be an instance of
                a class that inherits from BaseGrader.
            mapper: Optional mapper to transform the input data. Can be:
                - A dictionary mapping (e.g., {"input_text": "query"}) that renames fields
                - A callable function that takes the data dict and returns a transformed dict
                - None, in which case data is passed to the grader unchanged
            executor: Execution resource to manage the execution of the task

        Returns:
            GraderResult: The result of the evaluation from the grader. This can be:
                - GraderScore: For pointwise graders, contains score and explanation
                - GraderRank: For listwise graders, contains ranking and explanation
                - GraderError: If an exception occurred during evaluation

        Example:
            >>> # With a simple data transformation
            >>> data = {"question": "What is 2+2?", "response": "4"}
            >>> mapper = {"question": "query", "response": "answer"}
            >>> result = await GradingRunner._arun(data, AccuracyGrader(), mapper)
            >>>
            >>> # With a custom mapper function
            >>> def custom_mapper(item):
            ...     return {
            ...         "query": item["question"],
            ...         "answer": item["answer"],
            ...         "context": item.get("reference", "")
            ...     }
            >>> result = await GradingRunner._arun(data, ContextGrader(), custom_mapper)
        """
        timing_context = (
            timing_collector.measure(
                "grading_runner.single_evaluation",
                metadata={"grader_name": grader.name, **(timing_metadata or {})},
            )
            if timing_collector
            else nullcontext()
        )

        with timing_context:
            try:
                data = parse_data_with_mapper(data, mapper)
                # Create an isolated grader instance for this evaluation to prevent state sharing
                isolated_grader = copy.deepcopy(grader)

                # The grader itself handles the mapping internally
                return await isolated_grader.aevaluate(executor=executor, **data)
            except Exception as e:
                error_msg = f"Error in {grader.name} during evaluation: {str(e)}"
                logger.error(error_msg)
                return GraderError(
                    name=grader.name,
                    reason=f"Error in {grader.name} during evaluation",
                    error=error_msg,
                )

    def get_timing_records(self, name: str | None = None) -> list:
        """Return collected timing records for the grading workflow."""
        if self.timing_collector is None:
            return []
        return self.timing_collector.get_records(name=name)

    def get_timing_summary(self) -> dict[str, dict[str, float | int]]:
        """Return aggregate timing metrics collected by the runner."""
        if self.timing_collector is None:
            return {}
        return self.timing_collector.get_summary()

    def clear_timing_records(self) -> None:
        """Clear previously collected timing records."""
        if self.timing_collector is not None:
            self.timing_collector.clear()

    async def arun(
        self,
        dataset: List[dict],
        *args: Any,
        **kwargs: Any,
    ) -> RunnerResult:
        """Run evaluators on the provided data concurrently.

        This method executes all configured evaluators on the provided data samples
        concurrently. Results are organized by grader, with each grader containing
        results from all samples.

        Args:
            dataset: List of data samples to evaluate. Each sample is a dictionary
                containing the fields needed by the graders. For example:
                [
                    {"query": "What is the capital of France?", "answer": "Paris"},
                    {"query": "What is 2+2?", "answer": "4"}
                ]
            *args: Additional positional arguments (not used in current implementation).
            **kwargs: Additional keyword arguments (not used in current implementation).

        Returns:
            RunnerResult: Results of the evaluation run. This is a dictionary where each key
            is a grader name and each value is a list of results from that grader for all samples.

            The structure is:
            {
                "grader1_name": [           # Results from grader1
                    result1_for_sample1,
                    result1_for_sample2
                ],
                "grader2_name": [           # Results from grader2
                    result2_for_sample1,
                    result2_for_sample2
                ]
            }

        Raises:
            ValueError: If an aggregator name duplicates a grader name or another aggregator name.

        Example:
            >>> # Define graders
            >>> accuracy_grader = AccuracyGrader()
            >>> relevance_grader = RelevanceGrader()
            >>>
            >>> # Create grader configs
            >>> grader_configs = {
            ...     "accuracy": GraderConfig(grader=accuracy_grader),
            ...     "relevance": GraderConfig(grader=relevance_grader)
            ... }
            >>>
            >>> # Create runner
            >>> runner = GradingRunner(grader_configs, max_concurrency=10)
            >>>
            >>> # Data to evaluate
            >>> dataset = [
            ...     {"query": "What is the capital of France?", "answer": "Paris"},
            ...     {"query": "What is 2+2?", "answer": "4"}
            ... ]
            >>>
            >>> # Run evaluation
            >>> results = await runner.arun(dataset)
            >>>
            >>> # Process results
            >>> for grader_name, grader_results in results.items():
            ...     print(f"Results for {grader_name}:")
            ...     for i, result in enumerate(grader_results):
            ...         if hasattr(result, 'score'):
            ...             print(f"  Sample {i}: {result.score}")
            ...         elif hasattr(result, 'rank'):
            ...             print(f"  Sample {i}: {result.rank}")
            ...         else:
            ...             print(f"  Sample {i}: Error - {result.error}")
        """
        # The result dictionary shares a namespace between graders and aggregators.
        # Capture it before starting any grading so that a collision cannot erase
        # a grader result, even if the public configuration changes during a run.
        grader_configs = self.grader_configs.copy()
        aggregators = [(aggregator.__name__, aggregator) for aggregator in self.aggregators]
        output_names = set(grader_configs)
        for name, _ in aggregators:
            if name in output_names:
                raise ValueError(f"Duplicate grader or aggregator output name: {name!r}")
            output_names.add(name)

        timing_context = (
            self.timing_collector.measure(
                "grading_runner.dataset",
                metadata={
                    "dataset_size": len(dataset),
                    "grader_count": len(grader_configs),
                },
            )
            if self.timing_collector
            else nullcontext()
        )

        with timing_context:
            cases = tuple(dataset)
            configs = [(name, config.grader, config.mapper) for name, config in grader_configs.items()]
            executor = self.executor
            timing_collector = self.timing_collector

            def grades() -> Iterable[Coroutine[Any, Any, GraderResult]]:
                for name, grader, mapper in configs:
                    assert grader is not None
                    for index, case in enumerate(cases):
                        yield self._arun(
                            data=case,
                            grader=grader,
                            mapper=mapper,
                            executor=executor,
                            timing_collector=timing_collector,
                            timing_metadata={"grader_config_name": name, "sample_index": index},
                        )

            sample_count = len(cases)
            all_results = await _gather_grading_tasks(
                grades(),
                self.show_progress,
                "Evaluating a dataset",
                total=sample_count * len(configs),
                worker_limit=self._worker_limit,
            )
            grader_results: RunnerResult = {
                name: all_results[index * sample_count : (index + 1) * sample_count]
                for index, (name, _, _) in enumerate(configs)
            }

            # Aggregate results
            if aggregators:
                for aggregator_name, aggregator in aggregators:
                    grader_results[aggregator_name] = [None] * sample_count
                    for i in range(sample_count):
                        grader_results[aggregator_name][i] = aggregator(
                            {grader_name: grader_results[grader_name][i] for grader_name in grader_configs.keys()},
                        )
            return grader_results

    async def arun_multiple_datasets(
        self,
        datasets: List[List[dict]],
        *args: Any,
        **kwargs: Any,
    ) -> List[RunnerResult]:
        """Run evaluators on multiple datasets concurrently.

        All datasets share the same concurrency pool (max_concurrency) through
        the singleton ConcurrencyManager. Each dataset is processed by calling
        arun(), and results are returned as a list in the same order as the input datasets.

        Args:
            datasets: List of datasets, where each dataset is a list of data samples.
                Each sample is a dictionary containing the fields needed by the graders.
                For example:
                [
                    [{"query": "Q1", "answer": "A1"}, {"query": "Q2", "answer": "A2"}],
                    [{"query": "Q3", "answer": "A3"}]
                ]
            *args: Additional positional arguments passed to arun.
            **kwargs: Additional keyword arguments passed to arun.

        Returns:
            List[RunnerResult]: A list of RunnerResults, one for each dataset in the same order
            as the input datasets. Each RunnerResult is a dictionary mapping grader names to
            their results for all samples in that dataset.

            The structure is:
            [
                {  # Results for dataset 0
                    "grader1_name": [result1, result2, ...],
                    "grader2_name": [result1, result2, ...]
                },
                {  # Results for dataset 1
                    "grader1_name": [result1, result2, ...],
                    "grader2_name": [result1, result2, ...]
                },
                ...
            ]

        Example:
            >>> # Define graders
            >>> accuracy_grader = AccuracyGrader()
            >>> relevance_grader = RelevanceGrader()
            >>>
            >>> # Create grader configs
            >>> grader_configs = {
            ...     "accuracy": GraderConfig(grader=accuracy_grader),
            ...     "relevance": GraderConfig(grader=relevance_grader)
            ... }
            >>>
            >>> # Create runner
            >>> runner = GradingRunner(grader_configs, max_concurrency=10)
            >>>
            >>> # Multiple datasets to evaluate
            >>> datasets = [
            ...     [  # dataset 0: training set
            ...         {"query": "What is the capital of France?", "answer": "Paris"},
            ...         {"query": "What is 2+2?", "answer": "4"}
            ...     ],
            ...     [  # dataset 1: test set
            ...         {"query": "What is the capital of Spain?", "answer": "Madrid"}
            ...     ]
            ... ]
            >>>
            >>> # Run batch evaluation
            >>> results = await runner.arun_multiple_datasets(datasets)
            >>>
            >>> # Access results by index
            >>> train_results = results[0]
            >>> test_results = results[1]
            >>>
            >>> # Process results
            >>> for i, dataset_results in enumerate(results):
            ...     print(f"Results for dataset {i}:")
            ...     for grader_name, grader_results in dataset_results.items():
            ...         print(f"  {grader_name}:")
            ...         for j, result in enumerate(grader_results):
            ...             if hasattr(result, 'score'):
            ...                 print(f"    Sample {j}: {result.score}")

        Note:
            - All datasets share the same ConcurrencyManager singleton, ensuring that
              the total concurrent operations across all datasets respect max_concurrency.
            - Progress bar shows dataset-level progress (e.g., "3/5 datasets completed").
            - Each dataset maintains the order of samples and graders as specified.
            - When batch processing, individual arun() progress bars are disabled to avoid
              display conflicts with the batch-level progress bar.
        """
        timing_context = (
            self.timing_collector.measure(
                "grading_runner.multi_dataset",
                metadata={"dataset_count": len(datasets)},
            )
            if self.timing_collector
            else nullcontext()
        )

        with timing_context:
            # Suppress inner bars only in this batch's task context, not on the shared runner.
            enclosing = _BATCH_PROGRESS_RUNNERS.get()
            show_progress = self.show_progress
            token = _BATCH_PROGRESS_RUNNERS.set((*enclosing, self))

            try:
                # Create tasks for each dataset
                tasks = [self.arun(dataset, *args, **kwargs) for dataset in datasets]

                # Execute all dataset tasks concurrently with progress bar
                all_results = await _gather_grading_tasks(tasks, show_progress, f"Evaluating {len(tasks)} datasets")

                # Return results as a list
                return list(all_results)
            finally:
                _BATCH_PROGRESS_RUNNERS.reset(token)
