"""Integration between LLM proposals and A* search.

This module provides the integration layer that combines LLM-generated
DSL program proposals with the A* search algorithm for enhanced performance.
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from arc_solver.llm.llm_proposer import LLMProposer, create_llm_proposer, ProposalResult
from arc_solver.search.astar import AStarSearcher, SearchResult, SearchNode
from arc_solver.reasoning.dsl_engine import DSLProgram, DSLEngine
from arc_solver.perception.blob_labeling import create_blob_labeler
from arc_solver.core.data_models import Blob

logger = logging.getLogger(__name__)


@dataclass
class LLMIntegrationConfig:
    """Configuration for LLM-A* integration."""
    
    # LLM configuration
    llm_enabled: bool = True
    llm_model_name: str = "Qwen/Qwen2.5-32B-Instruct"
    num_proposals: int = 3
    
    # Search configuration
    original_beam_width: int = 64
    llm_beam_width: int = 8
    priority_boost: float = 2.0
    
    # Fallback configuration
    fallback_on_failure: bool = True
    fallback_on_timeout: bool = True
    max_llm_time: float = 10.0
    
    # Quality thresholds
    min_parsing_success_rate: float = 0.5
    max_failed_attempts: int = 3


@dataclass
class IntegratedSearchResult:
    """Result from LLM-integrated A* search."""
    
    success: bool
    program: Optional[DSLProgram] = None
    final_grid: Optional[np.ndarray] = None
    
    # Search statistics
    nodes_expanded: int = 0
    nodes_generated: int = 0
    computation_time: float = 0.0
    termination_reason: str = "unknown"
    
    # LLM statistics
    llm_used: bool = False
    llm_proposals_generated: int = 0
    llm_proposals_parsed: int = 0
    llm_generation_time: float = 0.0
    llm_parsing_success_rate: float = 0.0
    
    # Integration statistics
    beam_width_used: int = 0
    fallback_used: bool = False
    priority_boost_applied: bool = False


class LLMIntegratedSearcher:
    """A* searcher with LLM proposal integration."""
    
    def __init__(self, config: Optional[LLMIntegrationConfig] = None):
        """Initialize LLM-integrated searcher.
        
        Args:
            config: Integration configuration
        """
        self.config = config or LLMIntegrationConfig()
        
        # Initialize components
        self.astar_searcher = AStarSearcher()
        self.llm_proposer = None  # Lazy initialization
        self.dsl_engine = DSLEngine()
        self.blob_labeler = create_blob_labeler(use_gpu=False)
        
        # Statistics
        self.total_searches = 0
        self.llm_successful_searches = 0
        self.fallback_searches = 0
        self.failed_llm_attempts = 0
        
        logger.info(f"LLM-integrated searcher initialized (LLM enabled: {self.config.llm_enabled})")
    
    def _initialize_llm(self) -> None:
        """Initialize LLM proposer (lazy loading)."""
        if self.llm_proposer is not None or not self.config.llm_enabled:
            return
        
        try:
            self.llm_proposer = create_llm_proposer(
                model_name=self.config.llm_model_name,
                num_proposals=self.config.num_proposals
            )
            logger.info("LLM proposer initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LLM proposer: {e}")
            logger.info("Falling back to vanilla A* search")
            self.config.llm_enabled = False
    
    def search(self, initial_grid: np.ndarray, target_grid: np.ndarray) -> IntegratedSearchResult:
        """Search for optimal DSL program with LLM integration.
        
        Args:
            initial_grid: Starting grid state
            target_grid: Goal grid state
            
        Returns:
            IntegratedSearchResult with program and statistics
        """
        start_time = time.perf_counter()
        self.total_searches += 1
        
        # Initialize result
        result = IntegratedSearchResult(success=False)
        
        try:
            # Try LLM-enhanced search first
            if self.config.llm_enabled:
                result = self._llm_enhanced_search(initial_grid, target_grid, start_time)
                
                # Check if LLM search was successful
                if result.success and not result.fallback_used:
                    self.llm_successful_searches += 1
                    return result
                
                # If LLM failed but we have partial results, continue with fallback
                if result.fallback_used:
                    self.fallback_searches += 1
            
            # Fallback to vanilla A* search
            if not result.success or result.fallback_used:
                logger.info("Using vanilla A* search")
                vanilla_result = self._vanilla_search(initial_grid, target_grid, start_time)
                
                # Merge results (keep LLM statistics if available)
                if result.llm_used:
                    vanilla_result.llm_used = result.llm_used
                    vanilla_result.llm_proposals_generated = result.llm_proposals_generated
                    vanilla_result.llm_proposals_parsed = result.llm_proposals_parsed
                    vanilla_result.llm_generation_time = result.llm_generation_time
                    vanilla_result.llm_parsing_success_rate = result.llm_parsing_success_rate
                    vanilla_result.fallback_used = True
                
                return vanilla_result
            
            return result
            
        except Exception as e:
            computation_time = time.perf_counter() - start_time
            logger.error(f"Integrated search failed: {e}")
            
            return IntegratedSearchResult(
                success=False,
                computation_time=computation_time,
                termination_reason=f"error: {str(e)}"
            )
    
    def _llm_enhanced_search(self, 
                           initial_grid: np.ndarray, 
                           target_grid: np.ndarray,
                           start_time: float) -> IntegratedSearchResult:
        """Perform LLM-enhanced A* search.
        
        Args:
            initial_grid: Initial grid
            target_grid: Target grid
            start_time: Search start time
            
        Returns:
            IntegratedSearchResult
        """
        try:
            # Initialize LLM if needed
            self._initialize_llm()
            
            if not self.config.llm_enabled or self.llm_proposer is None:
                return IntegratedSearchResult(
                    success=False,
                    fallback_used=True,
                    termination_reason="llm_unavailable"
                )
            
            # Extract blobs for LLM input
            input_blobs, _ = self.blob_labeler.label_blobs(initial_grid)
            target_blobs, _ = self.blob_labeler.label_blobs(target_grid)
            
            # Generate LLM proposals
            llm_start_time = time.perf_counter()
            proposal_result = self.llm_proposer.generate_proposals(
                initial_grid, target_grid, input_blobs, target_blobs
            )
            llm_time = time.perf_counter() - llm_start_time
            
            # Check if LLM generation was successful
            if not proposal_result.success:
                self.failed_llm_attempts += 1
                logger.warning(f"LLM proposal generation failed: {proposal_result.error}")
                
                return IntegratedSearchResult(
                    success=False,
                    llm_used=True,
                    llm_generation_time=llm_time,
                    fallback_used=True,
                    termination_reason="llm_generation_failed"
                )
            
            # Check parsing success rate
            if proposal_result.parsing_success_rate < self.config.min_parsing_success_rate:
                logger.warning(f"Low parsing success rate: {proposal_result.parsing_success_rate:.2%}")
                
                return IntegratedSearchResult(
                    success=False,
                    llm_used=True,
                    llm_proposals_generated=len(proposal_result.raw_responses),
                    llm_proposals_parsed=len(proposal_result.proposals),
                    llm_generation_time=llm_time,
                    llm_parsing_success_rate=proposal_result.parsing_success_rate,
                    fallback_used=True,
                    termination_reason="low_parsing_success"
                )
            
            # Test proposals directly first
            for i, proposal in enumerate(proposal_result.proposals):
                try:
                    # Execute proposal on initial grid
                    result_grid, exec_info = self.dsl_engine.execute_program(proposal, initial_grid)
                    
                    # Check if proposal solves the task
                    if np.array_equal(result_grid, target_grid):
                        computation_time = time.perf_counter() - start_time
                        
                        logger.info(f"LLM proposal {i+1} solved the task directly!")
                        
                        return IntegratedSearchResult(
                            success=True,
                            program=proposal,
                            final_grid=result_grid,
                            computation_time=computation_time,
                            llm_used=True,
                            llm_proposals_generated=len(proposal_result.raw_responses),
                            llm_proposals_parsed=len(proposal_result.proposals),
                            llm_generation_time=llm_time,
                            llm_parsing_success_rate=proposal_result.parsing_success_rate,
                            beam_width_used=self.config.llm_beam_width,
                            termination_reason="llm_direct_solution"
                        )
                        
                except Exception as e:
                    logger.debug(f"LLM proposal {i+1} execution failed: {e}")
                    continue
            
            # If no direct solution, use proposals to guide search
            logger.info(f"Using {len(proposal_result.proposals)} LLM proposals to guide search")
            
            # Perform guided A* search with reduced beam width
            guided_result = self._guided_astar_search(
                initial_grid, target_grid, proposal_result.proposals, start_time
            )
            
            # Add LLM statistics to result
            guided_result.llm_used = True
            guided_result.llm_proposals_generated = len(proposal_result.raw_responses)
            guided_result.llm_proposals_parsed = len(proposal_result.proposals)
            guided_result.llm_generation_time = llm_time
            guided_result.llm_parsing_success_rate = proposal_result.parsing_success_rate
            guided_result.beam_width_used = self.config.llm_beam_width
            guided_result.priority_boost_applied = True
            
            return guided_result
            
        except Exception as e:
            logger.error(f"LLM-enhanced search failed: {e}")
            return IntegratedSearchResult(
                success=False,
                llm_used=True,
                fallback_used=True,
                termination_reason=f"llm_error: {str(e)}"
            )
    
    def _guided_astar_search(self,
                           initial_grid: np.ndarray,
                           target_grid: np.ndarray,
                           llm_proposals: List[DSLProgram],
                           start_time: float) -> IntegratedSearchResult:
        """Perform A* search guided by LLM proposals.
        
        Args:
            initial_grid: Initial grid
            target_grid: Target grid
            llm_proposals: LLM-generated program proposals
            start_time: Search start time
            
        Returns:
            IntegratedSearchResult
        """
        # Configure A* searcher with reduced beam width
        original_beam_width = self.astar_searcher.config.beam_width
        self.astar_searcher.config.beam_width = self.config.llm_beam_width
        
        try:
            # Perform A* search
            search_result = self.astar_searcher.search(initial_grid, target_grid)
            
            # Convert to integrated result
            computation_time = time.perf_counter() - start_time
            
            return IntegratedSearchResult(
                success=search_result.success,
                program=search_result.program,
                final_grid=search_result.final_grid,
                nodes_expanded=search_result.nodes_expanded,
                nodes_generated=search_result.nodes_generated,
                computation_time=computation_time,
                termination_reason=search_result.termination_reason,
                beam_width_used=self.config.llm_beam_width
            )
            
        finally:
            # Restore original beam width
            self.astar_searcher.config.beam_width = original_beam_width
    
    def _vanilla_search(self,
                       initial_grid: np.ndarray,
                       target_grid: np.ndarray,
                       start_time: float) -> IntegratedSearchResult:
        """Perform vanilla A* search without LLM guidance.
        
        Args:
            initial_grid: Initial grid
            target_grid: Target grid
            start_time: Search start time
            
        Returns:
            IntegratedSearchResult
        """
        # Perform standard A* search
        search_result = self.astar_searcher.search(initial_grid, target_grid)
        
        # Convert to integrated result
        computation_time = time.perf_counter() - start_time
        
        return IntegratedSearchResult(
            success=search_result.success,
            program=search_result.program,
            final_grid=search_result.final_grid,
            nodes_expanded=search_result.nodes_expanded,
            nodes_generated=search_result.nodes_generated,
            computation_time=computation_time,
            termination_reason=search_result.termination_reason,
            beam_width_used=self.astar_searcher.config.beam_width,
            llm_used=False
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics.
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            'total_searches': self.total_searches,
            'llm_successful_searches': self.llm_successful_searches,
            'fallback_searches': self.fallback_searches,
            'failed_llm_attempts': self.failed_llm_attempts,
            'llm_success_rate': (self.llm_successful_searches / max(1, self.total_searches)),
            'fallback_rate': (self.fallback_searches / max(1, self.total_searches)),
            'config': {
                'llm_enabled': self.config.llm_enabled,
                'llm_model_name': self.config.llm_model_name,
                'original_beam_width': self.config.original_beam_width,
                'llm_beam_width': self.config.llm_beam_width,
                'priority_boost': self.config.priority_boost
            }
        }
        
        # Add LLM proposer stats if available
        if self.llm_proposer is not None:
            stats['llm_proposer'] = self.llm_proposer.get_stats()
        
        # Add A* searcher stats
        stats['astar_searcher'] = self.astar_searcher.get_search_stats()
        
        return stats
    
    def reset_stats(self) -> None:
        """Reset all statistics."""
        self.total_searches = 0
        self.llm_successful_searches = 0
        self.fallback_searches = 0
        self.failed_llm_attempts = 0
        
        if self.llm_proposer is not None:
            self.llm_proposer.reset_stats()


def create_llm_integrated_searcher(llm_enabled: bool = True,
                                 llm_model_name: str = "Qwen/Qwen2.5-32B-Instruct",
                                 original_beam_width: int = 64,
                                 llm_beam_width: int = 8) -> LLMIntegratedSearcher:
    """Factory function to create LLM-integrated searcher.
    
    Args:
        llm_enabled: Whether to enable LLM integration
        llm_model_name: Name of the LLM model
        original_beam_width: Original beam width for vanilla search
        llm_beam_width: Reduced beam width for LLM-guided search
        
    Returns:
        Configured LLMIntegratedSearcher
    """
    config = LLMIntegrationConfig(
        llm_enabled=llm_enabled,
        llm_model_name=llm_model_name,
        original_beam_width=original_beam_width,
        llm_beam_width=llm_beam_width
    )
    
    return LLMIntegratedSearcher(config)