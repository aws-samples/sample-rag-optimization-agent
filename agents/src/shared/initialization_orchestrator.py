"""initialization_orchestrator.py - Phase 1 orchestrator for the DS Agent system.

Sequential workflow orchestrating Steps 1-3:
EDA Split Exploration → Data Splitting → EDA Initial Build.
Graph scaffolding removed — plain sequential Python calling preserved node logic.
"""

import json
import os
import random
import time
from collections import defaultdict
from logging import Logger
from typing import Any, Dict, List, Optional, Tuple

from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session, get_logger
from shared.config import DSConfig
from shared.models import SplitRecommendation

# Fixed random seed for reproducible splits
SPLIT_RANDOM_SEED: int = 42
MIN_QA_PAIRS: int = 10


class InitializationOrchestrator:  # pylint: disable=too-few-public-methods
    """
    Phase 1 orchestrator: from user inputs through data splitting to initial RAG config.

    Sequential workflow calling three node methods in order:
    _eda_split_exploration_node → _data_splitting_node → _eda_initial_build_node

    Uses DSAgentFactory for EDA agent creation and Context for audit logging.
    """

    logger: Logger = get_logger(f"{__name__}.InitializationOrchestrator")

    def __init__(
        self,
        user_inputs: Dict[str, Any],
        factory: "DSAgentFactory",
        ctx: "Context",
        config: DSConfig,
        session_id: str,
    ) -> None:
        """
        Initialize the Phase 1 orchestrator.

        Args:
            user_inputs: User-provided inputs (data_source, ground_truth_qa_dataset, etc.)
            factory: DSAgentFactory instance for creating EDA agents
            ctx: Context instance for audit logging and state
            config: DSConfig instance for configuration management
            session_id: Session identifier for this optimization run
        """
        self.user_inputs = user_inputs
        self.factory = factory
        self.ctx = ctx
        self.config = config
        self.session_id = session_id

        self.logger.info(
            "InitializationOrchestrator initialized — session: %s",
            session_id,
        )

    def run(self) -> Dict[str, Any]:
        """
        Execute the full Phase 1 initialization workflow.

        Calls three node methods sequentially.

        Returns:
            Dict with experiment_config and split_results for Phase 2 handoff.

        Raises:
            Exception: If any node fails
        """
        self.logger.info("Starting Phase 1: Initialization")

        # Node 1: EDA Split Exploration
        split_rec = self._eda_split_exploration_node()

        # Node 2: Data Splitting (deterministic Python)
        split_results = self._data_splitting_node(split_rec)

        # Node 3: EDA Initial Build
        experiment_config = self._eda_initial_build_node(split_results)

        self.logger.info("Phase 1 completed successfully")
        return {"experiment_config": experiment_config, "split_results": split_results}

    def _eda_split_exploration_node(self) -> SplitRecommendation:
        """
        Node 1: Invoke EDA Agent in split_exploration mode.

        Creates EDAAgent via factory, invokes with user_inputs, returns the
        SplitRecommendation model, and appends audit log entry.

        Returns:
            The SplitRecommendation the agent produced, with the two path
            fields filled in from user_inputs when the agent left them empty.

        Raises:
            Exception: If EDA Agent invocation or parsing fails
        """
        self.logger.info("Node 1: EDA Split Exploration — starting")

        user_inputs = self.user_inputs

        # Create EDA Agent in split_exploration mode via factory
        eda_agent = self.factory.eda_agent(mode="split_exploration")

        # Invoke agent — two-pass: tool loop then structured coercion
        agent_result = eda_agent.run_with_typed_output()

        # Parse result into the model the downstream nodes read attributes off
        if agent_result is None:
            raise RuntimeError("EDA Agent split_exploration returned None — check agent logs")
        # Strands AgentResult wraps the structured output
        if getattr(agent_result, "structured_output", None) is not None:
            split_rec = agent_result.structured_output
        elif isinstance(agent_result, SplitRecommendation):
            split_rec = agent_result
        elif isinstance(agent_result, dict):
            split_rec = SplitRecommendation(**agent_result)
        else:
            raise RuntimeError(f"EDA Agent returned unexpected type: {type(agent_result)}")

        # The agent may leave these two empty; the user's own inputs are the fallback.
        split_rec.qa_dataset_path = (
            split_rec.qa_dataset_path or user_inputs["ground_truth_qa_dataset"]
        )
        split_rec.raw_data_source = split_rec.raw_data_source or user_inputs["data_source"]

        # Append audit log entry
        self.ctx.append_log(
            "initialization",
            "eda_split_exploration",
            json.dumps({"strategy": split_rec.split_strategy}, default=str),
        )

        self.logger.info(
            "Node 1: EDA Split Exploration — completed, strategy=%s",
            split_rec.split_strategy,
        )

        return split_rec

    def _data_splitting_node(  # pylint: disable=too-many-locals
        self, split_rec: SplitRecommendation
    ) -> Dict[str, Any]:
        """
        Node 2: Execute data splitting deterministically.

        Reads split_recommendation, downloads Q&A JSONL from S3,
        groups by source document, splits at document-group level to prevent
        data leakage, validates no overlap, uploads split files to S3,
        and appends audit log entry.

        Args:
            split_rec: Split recommendation model from Node 1

        Returns:
            split_results dict

        Raises:
            ValueError: If fewer than MIN_QA_PAIRS or any split is empty
        """
        self.logger.info("Node 2: Data Splitting — starting")
        start_time = time.time()

        s3_bucket = os.environ.get("DS_S3_BUCKET", "")

        # Load Q&A dataset from S3
        qa_pairs = self.__load_qa_dataset(
            qa_dataset_path=split_rec.qa_dataset_path,
            s3_bucket=s3_bucket,
        )

        # Fail fast if insufficient data
        if len(qa_pairs) < MIN_QA_PAIRS:
            raise ValueError(
                f"Insufficient data: only {len(qa_pairs)} Q&A pairs found. "
                f"Minimum {MIN_QA_PAIRS} required for meaningful splitting."
            )

        # Group Q&A pairs by source document
        doc_groups = self.__group_by_document(qa_pairs=qa_pairs)

        # Execute the split at document-group level
        splits = self.__split_document_groups(
            doc_groups=doc_groups,
            split_rec=split_rec,
            qa_pairs=qa_pairs,
        )
        train_pairs, val_pairs, test_pairs = splits

        # Validate no document overlap and non-empty splits
        self.__validate_splits(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            test_pairs=test_pairs,
        )

        self.logger.info(
            "Split complete — train: %d, val: %d, test: %d",
            len(train_pairs),
            len(val_pairs),
            len(test_pairs),
        )

        # Upload splits and metadata to S3, build split_results
        split_results = self.__upload_splits_to_s3(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            test_pairs=test_pairs,
            qa_pairs=qa_pairs,
            split_rec=split_rec,
            s3_bucket=s3_bucket,
        )

        # Append audit log entry
        duration = round(time.time() - start_time, 1)
        self.ctx.append_log(
            "initialization",
            "data_splitting",
            json.dumps({
                "duration_seconds": duration,
                "status": "completed",
                "output_summary": {
                    "train_count": split_results["train_count"],
                    "val_count": split_results["val_count"],
                    "test_count": split_results["test_count"],
                    "train_doc_count": split_results["train_doc_count"],
                    "val_doc_count": split_results["val_doc_count"],
                    "test_doc_count": split_results["test_doc_count"],
                    "strategy": split_results["strategy"],
                    "overlap_check": "passed",
                },
            }, default=str),
        )

        self.logger.info("Node 2: Data Splitting — completed in %.1fs", duration)

        return split_results

    # ── Private helpers for data splitting ─────────────────────────

    def __load_qa_dataset(
        self, qa_dataset_path: str, s3_bucket: str
    ) -> List[Dict[str, Any]]:
        """
        Download and parse the ground truth JSONL file from S3.

        Normalizes field names: renames 'answer' to 'ground_truth_answer'
        if needed.

        Args:
            qa_dataset_path: S3 URI or key of the JSONL file
            s3_bucket: S3 bucket name

        Returns:
            List of Q&A pair dicts

        Raises:
            ValueError: If file cannot be loaded or parsed
        """
        # Parse S3 URI to extract key
        s3_key = qa_dataset_path
        if s3_key.startswith("s3://"):
            # Strip s3://amzn-s3-demo-bucket/ prefix
            parts = s3_key[5:].split("/", 1)
            if len(parts) == 2:
                s3_bucket = parts[0]
                s3_key = parts[1]

        self.logger.info("Loading Q&A dataset from s3://%s/%s", s3_bucket, s3_key)

        session = get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        response = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
        body = response["Body"].read().decode("utf-8")

        qa_pairs = []
        for line_num, line in enumerate(body.strip().split("\n"), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                self.logger.warning("Skipping invalid JSON at line %d: %s", line_num, e)
                continue

            # Normalize: rename 'answer' to 'ground_truth_answer'
            if "ground_truth_answer" not in record and "answer" in record:
                record["ground_truth_answer"] = record.pop("answer")

            qa_pairs.append(record)

        self.logger.info("Loaded %d Q&A pairs", len(qa_pairs))
        return qa_pairs

    @staticmethod
    def __get_source(record: Dict[str, Any]) -> str:
        """
        Extract source document identifier from a Q&A record.

        Args:
            record: Q&A pair dict

        Returns:
            Source document string, or a synthetic key if missing
        """
        metadata = record.get("metadata", {})
        return metadata.get("source", "")

    def __group_by_document(
        self, qa_pairs: List[Dict[str, Any]]
    ) -> Dict[str, List[int]]:
        """
        Group Q&A pair indices by source document.

        Records without metadata.source get a synthetic group key
        so each is treated as its own document.

        Args:
            qa_pairs: List of Q&A pair dicts

        Returns:
            Dict mapping source document key to list of indices
        """
        doc_groups: Dict[str, List[int]] = defaultdict(list)

        for idx, record in enumerate(qa_pairs):
            source = self.__get_source(record)
            if not source:
                source = f"unknown-{idx}"
            doc_groups[source].append(idx)

        self.logger.debug(
            "Grouped %d Q&A pairs into %d document groups",
            len(qa_pairs),
            len(doc_groups),
        )
        return dict(doc_groups)

    def __split_document_groups(
        self,
        doc_groups: Dict[str, List[int]],
        split_rec: SplitRecommendation,
        qa_pairs: List[Dict[str, Any]],
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """
        Split document groups into train/val/test sets.

        For random strategy: shuffle groups, assign by cumulative ratio.
        For stratified strategy: group by stratum, apply random split
        within each stratum.

        Args:
            doc_groups: Mapping of source doc to list of Q&A indices
            split_rec: Split recommendation model with ratios and strategy
            qa_pairs: Full list of Q&A pair dicts

        Returns:
            Tuple of (train_pairs, val_pairs, test_pairs)
        """
        rng = random.Random(SPLIT_RANDOM_SEED)
        train_ratio = split_rec.train_ratio
        val_ratio = split_rec.val_ratio
        strategy = split_rec.split_strategy
        strat_field = split_rec.stratification_field

        if strategy == "stratified" and strat_field:
            return self.__stratified_split(
                doc_groups=doc_groups,
                split_rec=split_rec,
                qa_pairs=qa_pairs,
                rng=rng,
            )

        if strategy == "stratified" and not strat_field:
            self.logger.warning(
                "Stratified split requested but no stratification_field "
                "provided — falling back to random split"
            )

        # Random split: shuffle document groups, assign by cumulative ratio
        return self.__random_split_groups(
            doc_groups=doc_groups,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            qa_pairs=qa_pairs,
            rng=rng,
        )

    def __random_split_groups(  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
        self,
        doc_groups: Dict[str, List[int]],
        train_ratio: float,
        val_ratio: float,
        qa_pairs: List[Dict[str, Any]],
        rng: random.Random,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """
        Random document-group-level split by cumulative ratio.

        Args:
            doc_groups: Mapping of source doc to list of Q&A indices
            train_ratio: Fraction for training set
            val_ratio: Fraction for validation set
            qa_pairs: Full list of Q&A pair dicts
            rng: Seeded random instance

        Returns:
            Tuple of (train_pairs, val_pairs, test_pairs)
        """
        group_keys = list(doc_groups.keys())
        rng.shuffle(group_keys)

        total_pairs = len(qa_pairs)
        train_target = int(total_pairs * train_ratio)
        val_target = int(total_pairs * (train_ratio + val_ratio))

        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []

        cumulative = 0
        for key in group_keys:
            indices = doc_groups[key]
            if cumulative < train_target:
                train_idx.extend(indices)
            elif cumulative < val_target:
                val_idx.extend(indices)
            else:
                test_idx.extend(indices)
            cumulative += len(indices)

        return (
            [qa_pairs[i] for i in train_idx],
            [qa_pairs[i] for i in val_idx],
            [qa_pairs[i] for i in test_idx],
        )

    def __stratified_split(  # pylint: disable=too-many-locals
        self,
        doc_groups: Dict[str, List[int]],
        split_rec: SplitRecommendation,
        qa_pairs: List[Dict[str, Any]],
        rng: random.Random,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """
        Stratified split: within each stratum, apply document-group-level split.

        Groups documents by their dominant stratum value, then applies
        the same cumulative-ratio split within each stratum.

        Args:
            doc_groups: Mapping of source doc to list of Q&A indices
            split_rec: Split recommendation model with ratios and strategy
            qa_pairs: Full list of Q&A pair dicts
            rng: Seeded random instance

        Returns:
            Tuple of (train_pairs, val_pairs, test_pairs)
        """
        strat_field = split_rec.stratification_field or ""
        train_ratio = split_rec.train_ratio
        val_ratio = split_rec.val_ratio

        # Check if stratification field exists in records
        has_field = any(
            record.get(strat_field) or record.get("metadata", {}).get(strat_field)
            for record in qa_pairs
        )
        if not has_field:
            self.logger.warning(
                "Stratification field '%s' not found in records — "
                "falling back to random split",
                strat_field,
            )
            return self.__random_split_groups(
                doc_groups=doc_groups,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                qa_pairs=qa_pairs,
                rng=rng,
            )

        # Assign each document group to its dominant stratum
        strata_groups = self.__assign_strata(
            doc_groups=doc_groups,
            strat_field=strat_field,
            qa_pairs=qa_pairs,
        )

        # Within each stratum, apply document-group-level random split
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []

        for _, stratum_doc_keys in strata_groups.items():
            rng.shuffle(stratum_doc_keys)

            stratum_total = sum(len(doc_groups[k]) for k in stratum_doc_keys)
            train_target = int(stratum_total * train_ratio)
            val_target = int(stratum_total * (train_ratio + val_ratio))

            cumulative = 0
            for doc_key in stratum_doc_keys:
                indices = doc_groups[doc_key]
                if cumulative < train_target:
                    train_idx.extend(indices)
                elif cumulative < val_target:
                    val_idx.extend(indices)
                else:
                    test_idx.extend(indices)
                cumulative += len(indices)

        return (
            [qa_pairs[i] for i in train_idx],
            [qa_pairs[i] for i in val_idx],
            [qa_pairs[i] for i in test_idx],
        )

    @staticmethod
    def __assign_strata(
        doc_groups: Dict[str, List[int]],
        strat_field: str,
        qa_pairs: List[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        """
        Assign each document group to its dominant stratum value.

        Args:
            doc_groups: Mapping of source doc to list of Q&A indices
            strat_field: Field to stratify by
            qa_pairs: Full list of Q&A pair dicts

        Returns:
            Dict mapping stratum value to list of document group keys
        """
        strata_groups: Dict[str, List[str]] = defaultdict(list)
        for doc_key, indices in doc_groups.items():
            stratum_counts: Dict[str, int] = defaultdict(int)
            for idx in indices:
                record = qa_pairs[idx]
                value = record.get(strat_field) or record.get("metadata", {}).get(
                    strat_field, "unknown"
                )
                stratum_counts[str(value)] += 1
            dominant = max(stratum_counts, key=stratum_counts.get)
            strata_groups[dominant].append(doc_key)
        return dict(strata_groups)

    def __validate_splits(
        self,
        train_pairs: List[Dict[str, Any]],
        val_pairs: List[Dict[str, Any]],
        test_pairs: List[Dict[str, Any]],
    ) -> None:
        """
        Validate splits: no document overlap and no empty splits.

        Args:
            train_pairs: Training split Q&A pairs
            val_pairs: Validation split Q&A pairs
            test_pairs: Test split Q&A pairs

        Raises:
            ValueError: If document overlap detected or any split is empty
        """
        # Check non-empty
        for name, pairs in [
            ("train", train_pairs),
            ("val", val_pairs),
            ("test", test_pairs),
        ]:
            if not pairs:
                raise ValueError(
                    f"Split '{name}' is empty after document-group splitting. "
                    "Dataset may have too few source documents."
                )

        # Check no document overlap
        train_sources = {
            self.__get_source(p) for p in train_pairs if self.__get_source(p)
        }
        val_sources = {self.__get_source(p) for p in val_pairs if self.__get_source(p)}
        test_sources = {
            self.__get_source(p) for p in test_pairs if self.__get_source(p)
        }

        train_val = train_sources & val_sources
        train_test = train_sources & test_sources
        val_test = val_sources & test_sources

        overlaps = []
        if train_val:
            overlaps.append(f"train/val: {train_val}")
        if train_test:
            overlaps.append(f"train/test: {train_test}")
        if val_test:
            overlaps.append(f"val/test: {val_test}")

        if overlaps:
            raise ValueError(
                f"Document overlap detected between splits: {'; '.join(overlaps)}"
            )

        self.logger.debug("Document overlap check passed")

    def __upload_jsonl(
        self,
        records: List[Dict[str, Any]],
        s3_bucket: str,
        s3_key: str,
    ) -> None:
        """
        Write a list of records as a JSONL file to S3.

        Args:
            records: List of dicts to write as JSONL
            s3_bucket: S3 bucket name
            s3_key: S3 object key
        """
        body = "\n".join(json.dumps(record, default=str) for record in records)

        session = get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=body,
            ContentType="application/jsonlines",
        )

        self.logger.debug(
            "Uploaded %d records to s3://%s/%s",
            len(records),
            s3_bucket,
            s3_key,
        )

    def __upload_splits_to_s3(  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
        self,
        train_pairs: List[Dict[str, Any]],
        val_pairs: List[Dict[str, Any]],
        test_pairs: List[Dict[str, Any]],
        qa_pairs: List[Dict[str, Any]],
        split_rec: SplitRecommendation,
        s3_bucket: str,
    ) -> Dict[str, Any]:
        """
        Upload train/val/test JSONL files and split_metadata.json to S3.

        Args:
            train_pairs: Training split Q&A pairs
            val_pairs: Validation split Q&A pairs
            test_pairs: Test split Q&A pairs
            qa_pairs: Full Q&A dataset (for total count)
            split_rec: Split recommendation model
            s3_bucket: S3 bucket name

        Returns:
            split_results dict
        """
        splits_prefix = f"sessions/{self.session_id}/splits"

        # Upload JSONL files
        for name, records in [
            ("train_qa", train_pairs),
            ("val_qa", val_pairs),
            ("test_qa", test_pairs),
        ]:
            self.__upload_jsonl(
                records=records,
                s3_bucket=s3_bucket,
                s3_key=f"{splits_prefix}/{name}.jsonl",
            )

        # Count documents per split
        train_doc_count = len({self.__get_source(p) for p in train_pairs})
        val_doc_count = len({self.__get_source(p) for p in val_pairs})
        test_doc_count = len({self.__get_source(p) for p in test_pairs})
        total_count = len(qa_pairs)

        # Build and upload split metadata
        split_metadata = {
            "strategy": split_rec.split_strategy,
            "stratification_field": split_rec.stratification_field,
            "requested_ratios": {
                "train": split_rec.train_ratio,
                "val": split_rec.val_ratio,
                "test": split_rec.test_ratio,
            },
            "actual_ratios": {
                "train": round(len(train_pairs) / total_count, 4),
                "val": round(len(val_pairs) / total_count, 4),
                "test": round(len(test_pairs) / total_count, 4),
            },
            "counts": {
                "train": len(train_pairs),
                "val": len(val_pairs),
                "test": len(test_pairs),
                "total": total_count,
            },
            "doc_counts": {
                "train": train_doc_count,
                "val": val_doc_count,
                "test": test_doc_count,
            },
            "random_seed": SPLIT_RANDOM_SEED,
        }

        session = get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=f"{splits_prefix}/split_metadata.json",
            Body=json.dumps(split_metadata, indent=2),
            ContentType="application/json",
        )

        return {
            "train_qa_path": f"s3://{s3_bucket}/{splits_prefix}/train_qa.jsonl",
            "val_qa_path": f"s3://{s3_bucket}/{splits_prefix}/val_qa.jsonl",
            "test_qa_path": f"s3://{s3_bucket}/{splits_prefix}/test_qa.jsonl",
            "split_metadata_path": f"s3://{s3_bucket}/{splits_prefix}/split_metadata.json",
            "train_count": len(train_pairs),
            "val_count": len(val_pairs),
            "test_count": len(test_pairs),
            "total_count": total_count,
            "train_doc_count": train_doc_count,
            "val_doc_count": val_doc_count,
            "test_doc_count": test_doc_count,
            "strategy": split_rec.split_strategy,
            "stratification_field": split_rec.stratification_field,
            "random_seed": SPLIT_RANDOM_SEED,
        }

    def _eda_initial_build_node(self, split_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Node 3: Invoke EDA Agent in initial_build mode.

        Creates EDAAgent via factory, invokes with training fold index from
        split_results, returns ExperimentConfig as a dict, and appends audit
        log entry.

        Args:
            split_results: Split results dict from Node 2

        Returns:
            experiment_config dict

        Raises:
            Exception: If EDA Agent invocation or parsing fails
        """
        self.logger.info("Node 3: EDA Initial Build — starting")

        user_inputs = self.user_inputs

        # Create EDA Agent in initial_build mode via factory
        # Pass split_results context via extra_instructions so agent can reference it
        extra = json.dumps({
            "train_qa_path": split_results["train_qa_path"],
            "train_doc_count": split_results.get("train_doc_count", 0),
            "train_count": split_results.get("train_count", 0),
            "data_source": user_inputs["data_source"],
        }, default=str)
        eda_agent = self.factory.eda_agent(
            mode="initial_build",
            extra_instructions=f"Training fold context:\n{extra}",
        )

        # Invoke agent — two-pass: tool loop then ExperimentConfig coercion
        agent_result = eda_agent.run_with_typed_output()

        # Parse result: should be an ExperimentConfig Pydantic model
        if agent_result is None:
            raise RuntimeError("EDA Agent initial_build returned None — check agent logs")
        # Strands AgentResult wraps the structured output
        if hasattr(agent_result, 'structured_output') and agent_result.structured_output is not None:
            experiment_config = agent_result.structured_output.model_dump()
        elif hasattr(agent_result, 'model_dump'):
            experiment_config = agent_result.model_dump()
        elif isinstance(agent_result, dict):
            experiment_config = agent_result
        else:
            raise RuntimeError(f"EDA Agent returned unexpected type: {type(agent_result)}")

        # Append audit log entry
        self.ctx.append_log(
            "initialization",
            "eda_initial_build",
            json.dumps({"model": experiment_config.get("generator_model")}, default=str),
        )

        self.logger.info(
            "Node 3: EDA Initial Build — completed, model=%s, chunking=%s",
            experiment_config.get("generator_model"),
            experiment_config.get("chunking_strategy"),
        )

        return experiment_config
