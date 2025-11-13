import json
import numpy as np
from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_predictions(
    annotation_file: str,
    prediction_file: str,
    output_prefix: str = 'results'
) -> Dict[str, float]:
    print(f"Loading annotations from: {annotation_file}")
    coco = COCO(annotation_file)
    
    print(f"Loading predictions from: {prediction_file}")
    coco_result = coco.loadRes(prediction_file)
    
    coco_eval = COCOEvalCap(coco, coco_result)
    
    print("Running evaluation...")
    coco_eval.evaluate()
    
    print("\n=== Evaluation Results ===")
    for metric, score in coco_eval.eval.items():
        print(f"{metric}: {score:.4f}")
    
    results_file = f"{output_prefix}_metrics.json"
    with open(results_file, 'w') as f:
        json.dump(coco_eval.eval, f, indent=2)
    print(f"\nResults saved to: {results_file}")
    
    return coco_eval.eval


def compare_results(
    baseline_results: Dict[str, float],
    adaptive_results: Dict[str, float],
    baseline_stats: List[Dict],
    adaptive_stats: List[Dict],
    output_file: str = 'comparison.png'
):
    baseline_avg_tokens = np.mean([1024 for _ in baseline_stats])
    adaptive_avg_tokens = np.mean([s['token_budget'] for s in adaptive_stats])
    
    metrics = ['CIDEr', 'BLEU_4', 'METEOR', 'SPICE']
    baseline_scores = [baseline_results.get(m, 0) for m in metrics]
    adaptive_scores = [adaptive_results.get(m, 0) for m in metrics]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[0].bar(x - width/2, baseline_scores, width, label='Baseline', alpha=0.8)
    axes[0].bar(x + width/2, adaptive_scores, width, label='Adaptive (ATS)', alpha=0.8)
    axes[0].set_xlabel('Metrics')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Performance Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    for i, (baseline, adaptive) in enumerate(zip(baseline_scores, adaptive_scores)):
        if baseline > 0:
            change = ((adaptive - baseline) / baseline) * 100
            y_pos = max(baseline, adaptive) + 0.02
            color = 'green' if change >= 0 else 'red'
            axes[0].text(i, y_pos, f'{change:+.1f}%', 
                        ha='center', fontsize=9, color=color, weight='bold')
    
    token_data = {
        'Baseline': baseline_avg_tokens,
        'Adaptive (ATS)': adaptive_avg_tokens
    }
    
    bars = axes[1].bar(token_data.keys(), token_data.values(), alpha=0.8, 
                       color=['#3498db', '#2ecc71'])
    axes[1].set_ylabel('Average Tokens per Image')
    axes[1].set_title('Token Efficiency')
    axes[1].grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=11, weight='bold')
    
    reduction = ((baseline_avg_tokens - adaptive_avg_tokens) / baseline_avg_tokens) * 100
    axes[1].text(0.5, max(token_data.values()) * 0.9, 
                f'{reduction:.1f}% reduction',
                ha='center', fontsize=12, color='green', weight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved to: {output_file}")
    
    print("\n=== Summary ===")
    print(f"Token Reduction: {reduction:.1f}%")
    print(f"Baseline Avg Tokens: {baseline_avg_tokens:.0f}")
    print(f"Adaptive Avg Tokens: {adaptive_avg_tokens:.0f}")
    print("\nPerformance Changes:")
    for metric, baseline, adaptive in zip(metrics, baseline_scores, adaptive_scores):
        if baseline > 0:
            change = ((adaptive - baseline) / baseline) * 100
            print(f"  {metric}: {change:+.1f}%")


def analyze_complexity_distribution(
    complexity_stats: List[Dict],
    output_file: str = 'complexity_distribution.png'
):
    complexity_scores = [s['complexity_score'] for s in complexity_stats]
    edge_densities = [s['edge_density'] for s in complexity_stats]
    texture_variances = [s['texture_variance'] for s in complexity_stats]
    semantic_richness = [s['semantic_richness'] for s in complexity_stats]
    token_budgets = [s['token_budget'] for s in complexity_stats]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].hist(complexity_scores, bins=30, alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(np.mean(complexity_scores), color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {np.mean(complexity_scores):.3f}')
    axes[0, 0].set_xlabel('Complexity Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Complexity Score Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    axes[0, 1].hist(token_budgets, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].axvline(np.mean(token_budgets), color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {np.mean(token_budgets):.0f}')
    axes[0, 1].set_xlabel('Token Budget')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Token Budget Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    components = ['Edge\nDensity', 'Texture\nVariance', 'Semantic\nRichness']
    component_means = [
        np.mean(edge_densities),
        np.mean(texture_variances),
        np.mean(semantic_richness)
    ]
    
    bars = axes[1, 0].bar(components, component_means, alpha=0.7, 
                          color=['#e74c3c', '#f39c12', '#9b59b6'])
    axes[1, 0].set_ylabel('Average Score')
    axes[1, 0].set_title('Complexity Component Contributions')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom')
    
    axes[1, 1].scatter(complexity_scores, token_budgets, alpha=0.5, s=10)
    axes[1, 1].set_xlabel('Complexity Score')
    axes[1, 1].set_ylabel('Token Budget')
    axes[1, 1].set_title('Token Budget vs Complexity Score')
    axes[1, 1].grid(alpha=0.3)
    
    z = np.polyfit(complexity_scores, token_budgets, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(complexity_scores), max(complexity_scores), 100)
    axes[1, 1].plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, 
                    label=f'Trend: y={z[0]:.0f}x+{z[1]:.0f}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Complexity distribution plot saved to: {output_file}")
    
    print("\n=== Complexity Statistics ===")
    print(f"Mean complexity score: {np.mean(complexity_scores):.3f} ± {np.std(complexity_scores):.3f}")
    print(f"Mean token budget: {np.mean(token_budgets):.0f} ± {np.std(token_budgets):.0f}")
    print(f"Token budget range: [{min(token_budgets)}, {max(token_budgets)}]")
    print(f"\nComponent averages:")
    print(f"  Edge density: {np.mean(edge_densities):.3f}")
    print(f"  Texture variance: {np.mean(texture_variances):.3f}")
    print(f"  Semantic richness: {np.mean(semantic_richness):.3f}")


def create_detailed_report(
    baseline_results: Dict[str, float],
    adaptive_results: Dict[str, float],
    baseline_stats: List[Dict],
    adaptive_stats: List[Dict],
    output_file: str = 'detailed_report.txt'
):
    baseline_avg_tokens = 1024
    adaptive_avg_tokens = np.mean([s['token_budget'] for s in adaptive_stats])
    token_reduction = ((baseline_avg_tokens - adaptive_avg_tokens) / baseline_avg_tokens) * 100
    
    report = []
    report.append("=" * 80)
    report.append("ADAPTIVE TOKENIZATION STRATEGY (ATS) - EVALUATION REPORT")
    report.append("=" * 80)
    report.append("")
    
    report.append("1. TOKEN EFFICIENCY")
    report.append("-" * 80)
    report.append(f"Baseline average tokens:     {baseline_avg_tokens:.0f}")
    report.append(f"Adaptive average tokens:     {adaptive_avg_tokens:.0f}")
    report.append(f"Token reduction:             {token_reduction:.1f}%")
    report.append("")
    
    report.append("2. PERFORMANCE METRICS")
    report.append("-" * 80)
    report.append(f"{'Metric':<15} {'Baseline':<12} {'Adaptive':<12} {'Change':<12}")
    report.append("-" * 80)
    
    metrics = ['CIDEr', 'BLEU_4', 'METEOR', 'SPICE']
    total_change = 0
    for metric in metrics:
        baseline_score = baseline_results.get(metric, 0)
        adaptive_score = adaptive_results.get(metric, 0)
        if baseline_score > 0:
            change = ((adaptive_score - baseline_score) / baseline_score) * 100
            total_change += change
            report.append(f"{metric:<15} {baseline_score:<12.4f} {adaptive_score:<12.4f} {change:+.2f}%")
    
    avg_change = total_change / len(metrics)
    report.append("-" * 80)
    report.append(f"Average performance change: {avg_change:+.2f}%")
    report.append("")
    
    complexity_scores = [s['complexity_score'] for s in adaptive_stats]
    edge_densities = [s['edge_density'] for s in adaptive_stats]
    texture_variances = [s['texture_variance'] for s in adaptive_stats]
    semantic_richness = [s['semantic_richness'] for s in adaptive_stats]
    
    report.append("3. COMPLEXITY STATISTICS")
    report.append("-" * 80)
    report.append(f"Average complexity score:    {np.mean(complexity_scores):.3f} ± {np.std(complexity_scores):.3f}")
    report.append(f"Average edge density:        {np.mean(edge_densities):.3f}")
    report.append(f"Average texture variance:    {np.mean(texture_variances):.3f}")
    report.append(f"Average semantic richness:   {np.mean(semantic_richness):.3f}")
    report.append("")
    
    report.append("4. EFFICIENCY-QUALITY TRADEOFF")
    report.append("-" * 80)
    report.append(f"Tokens saved:                {token_reduction:.1f}%")
    report.append(f"Performance cost:            {avg_change:.1f}%")
    efficiency_ratio = abs(token_reduction / avg_change) if avg_change != 0 else float('inf')
    report.append(f"Efficiency ratio:            {efficiency_ratio:.2f}x")
    report.append("  (tokens saved per 1% performance drop)")
    report.append("")
    
    report.append("5. KEY FINDINGS")
    report.append("-" * 80)
    report.append(f"✓ ATS reduces token count by {token_reduction:.1f}% on average")
    report.append(f"✓ Performance degradation is {abs(avg_change):.1f}% across metrics")
    report.append(f"✓ CIDEr changes by {((adaptive_results.get('CIDEr', 0) - baseline_results.get('CIDEr', 0)) / baseline_results.get('CIDEr', 1)) * 100:+.1f}%")
    report.append(f"✓ Token allocation adapts based on image complexity")
    report.append(f"✓ Simple images processed with ~{min([s['token_budget'] for s in adaptive_stats])} tokens")
    report.append(f"✓ Complex images processed with ~{max([s['token_budget'] for s in adaptive_stats])} tokens")
    report.append("")
    
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    with open(output_file, 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\nDetailed report saved to: {output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate COCO Caption predictions')
    parser.add_argument('--ann_file', type=str, required=True,
                       help='Path to COCO annotations file')
    parser.add_argument('--baseline_pred', type=str, default='baseline_predictions.json',
                       help='Path to baseline predictions')
    parser.add_argument('--adaptive_pred', type=str, default='adaptive_predictions.json',
                       help='Path to adaptive predictions')
    parser.add_argument('--mode', type=str, default='compare',
                       choices=['evaluate', 'compare'],
                       help='Mode: evaluate single or compare two models')
    
    args = parser.parse_args()
    
    if args.mode == 'evaluate':
        evaluate_predictions(args.ann_file, args.baseline_pred)
    
    elif args.mode == 'compare':
        print("Evaluating baseline model...")
        baseline_results = evaluate_predictions(
            args.ann_file, 
            args.baseline_pred,
            output_prefix='baseline'
        )
        
        print("\nEvaluating adaptive model...")
        adaptive_results = evaluate_predictions(
            args.ann_file,
            args.adaptive_pred,
            output_prefix='adaptive'
        )
        
        try:
            with open('baseline_stats.json', 'r') as f:
                baseline_stats = json.load(f)
            with open('adaptive_stats.json', 'r') as f:
                adaptive_stats = json.load(f)
            
            compare_results(baseline_results, adaptive_results, 
                          baseline_stats, adaptive_stats)
            analyze_complexity_distribution(adaptive_stats)
            create_detailed_report(baseline_results, adaptive_results,
                                 baseline_stats, adaptive_stats)
        except FileNotFoundError:
            print("Warning: Complexity stats files not found. Skipping visualizations.")
