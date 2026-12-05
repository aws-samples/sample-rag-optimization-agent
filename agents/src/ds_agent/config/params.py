"""CLI parameters and context/factory construction."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from ds_agent.utils.aws import get_logger, get_session_id

logger = get_logger(__name__)


@dataclass
class CLIParams:
    """Command-line parameters for ds-chat and ds dispatcher."""

    project_dir: str = "."
    data_source: str = ""
    ground_truth_dataset: str = ""
    task_description: str = ""
    score_target: float = 0.90
    max_experiments: int = 30
    session_id: str = ""

    @staticmethod
    def arg_parser(prog: str = "ds") -> argparse.ArgumentParser:
        """Build argument parser for CLI entry points.

        Returns:
            Configured ArgumentParser instance.
        """
        p = argparse.ArgumentParser(prog=prog, description="DS Agent RAG Optimizer")
        p.add_argument("--project-dir", default=".", help="Local project directory")
        p.add_argument("--data-source", default="", help="S3 URI for source documents")
        p.add_argument(
            "--ground-truth", default="", help="S3 URI for ground truth QA file"
        )
        p.add_argument(
            "--task-description", default="", help="Path to .md file or inline text"
        )
        p.add_argument("--score-target", type=float, default=0.90)
        p.add_argument("--max-experiments", type=int, default=30)
        p.add_argument("--session-id", default="", help="Resume existing session")
        return p

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> CLIParams:
        """Construct CLIParams from parsed argparse Namespace.

        If task_description points to a file, reads its content.
        If session_id is empty, generates a new one.
        """
        task_desc = args.task_description
        if task_desc and os.path.isfile(task_desc):
            with open(task_desc, "r", encoding="utf-8") as f:
                task_desc = f.read()

        return cls(
            project_dir=args.project_dir,
            data_source=args.data_source,
            ground_truth_dataset=args.ground_truth,
            task_description=task_desc,
            score_target=args.score_target,
            max_experiments=args.max_experiments,
            session_id=args.session_id or get_session_id(),
        )

    def build_context_and_factory(self):
        """Create Context with project_dir set, load state if session_id exists, build DSAgentFactory.

        Returns:
            Tuple of (Context, DSAgentFactory).
        """
        from ds_agent.agents.agent_factory import DSAgentFactory
        from ds_agent.context import Context, S3Paths

        bucket = os.environ.get("DS_S3_BUCKET", "")
        s3_paths = (
            S3Paths(bucket=bucket, session_id=self.session_id) if bucket else None
        )

        ctx = Context(
            s3_paths=s3_paths,
            project_dir=self.project_dir,
            session_id=self.session_id,
            data_source=self.data_source,
            ground_truth_dataset=self.ground_truth_dataset,
            task_description=self.task_description,
            score_target=self.score_target,
            max_experiments=self.max_experiments,
        )

        # Load existing state — tries local file first, falls back to S3
        # (Context.load_state() handles both paths internally)
        loaded = ctx.load_state()
        if loaded:
            logger.info("Resumed session %s from pipeline_state.json", ctx.session_id)
            # Keep the loaded session_id for continuity
            self.session_id = ctx.session_id
        # CLI args override loaded state if explicitly provided
        if self.data_source:
            ctx.data_source = self.data_source
        if self.ground_truth_dataset:
            ctx.ground_truth_dataset = self.ground_truth_dataset
        if self.task_description:
            ctx.task_description = self.task_description

        # Attach the observability substrate — session-scoped, config-gated.
        from shared.config import DSConfig
        from shared.observability import build_observability

        cfg = DSConfig()
        ctx.observability = build_observability(
            self.session_id,
            enabled=cfg.metrics_enabled,
            bucket=bucket,
            prefix=cfg.metrics_s3_prefix,
        )

        factory = DSAgentFactory(ctx=ctx)

        # Persist CLI args immediately so subsequent runs only need --project-dir
        if ctx.has_valid_configuration() and Path(ctx.project_dir).is_dir():
            ctx.save_state()

        return ctx, factory
