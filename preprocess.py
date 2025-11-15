"""
Data Preprocessing Script for Gene Expression Classification
Handles loading, cleaning, and initial analysis of gene expression data
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from glob import glob

class GeneExpressionPreprocessor:
    def __init__(self, data_dir="dataset", output_dir="processed_data", cardio_only=False):
        """Initialize preprocessor"""
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.metadata_file = os.path.join(data_dir, "ADEx_data/metadata.tsv")
        self.adex_data_path = os.path.join(data_dir, "ADEx_data")
        self.gds_file = os.path.join(data_dir, "GDS4719_full.soft")
        self.gse_file = os.path.join(data_dir, "GSE66360_series_matrix.txt")
        self.cardio_only = cardio_only
        
        # Create output directories
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(output_dir, "plots")).mkdir(parents=True, exist_ok=True)
        
        # Store processed data
        self.metadata = None
        self.adex_data = {}  # Store ADEx datasets
        self.cardio_data = {}  # Store cardiovascular datasets
        self.common_genes = None  # Store common genes across datasets

    def load_metadata(self):
        """Load and process metadata"""
        print("Loading metadata...")
        try:
            self.metadata = pd.read_csv(self.metadata_file, sep='\t')
            print(f"Metadata shape: {self.metadata.shape}\n")
            print("Metadata Summary:")
            print(self.metadata.describe(include='all'))
            
            # Generate metadata visualizations
            self.plot_metadata_summary()
            
        except Exception as e:
            print(f"Error loading metadata: {str(e)}")
            self.metadata = None
    
    def plot_distribution(self, data, dataset_name, category):
        """Plot expression distribution for a dataset"""
        plt.figure(figsize=(12, 6))
        
        # Plot distribution of mean expression values
        mean_expr = data.mean(axis=1)
        sns.histplot(mean_expr, bins=50)
        plt.title(f'Expression Distribution - {dataset_name}')
        plt.xlabel('Mean Expression Value')
        plt.ylabel('Count')
        
        # Save plot
        plt.savefig(os.path.join(self.output_dir, "plots", 
                                f"distribution_{category}_{dataset_name}.png"))
        plt.close()
    
    def plot_metadata_summary(self):
        """Generate metadata summary visualizations"""
        if self.metadata is None:
            return
            
        # Plot sample distribution by experimental strategy
        plt.figure(figsize=(12, 6))
        self.metadata['Experimental Strategy'].value_counts().plot(kind='bar')
        plt.title('Sample Distribution by Experimental Strategy')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "plots", 
                                "metadata_exp_strategy.png"))
        plt.close()
        
        # Plot sample distribution by cell type
        if 'Cell Type' in self.metadata.columns:
            plt.figure(figsize=(12, 6))
            self.metadata['Cell Type'].value_counts().head(10).plot(kind='bar')
            plt.title('Top 10 Cell Types')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "plots", 
                                    "metadata_cell_types.png"))
            plt.close()
        
        # Gender distribution
        if 'Gender' in self.metadata.columns:
            plt.figure(figsize=(8, 8))
            self.metadata['Gender'].value_counts().plot(kind='pie', autopct='%1.1f%%')
            plt.title('Gender Distribution')
            plt.savefig(os.path.join(self.output_dir, "plots", 
                                    "metadata_gender.png"))
            plt.close()

    def process_and_analyze_data(self):
        """Process and analyze the gene expression data"""
        # Load metadata
        self.load_metadata()
        
        # Store gene lists for finding common genes
        all_gene_lists = []
        
        if not self.cardio_only:
            print("\nProcessing autoimmune data...")
            # Process ADEx data
            adex_files = [f for f in glob(os.path.join(self.adex_data_path, "*.tsv"))
                         if "metadata" not in f]
            print(f"Found {len(adex_files)} ADEx data files")
            for file in adex_files:
                try:
                    print(f"\nProcessing {Path(file).stem}...")
                    data = pd.read_csv(file, sep='\t', index_col=0)
                    
                    # Basic preprocessing: remove missing values and duplicates
                    data = data.dropna(how='all')
                    data = data.loc[~data.index.duplicated(keep='first')]
                    
                    print(f"Shape after cleaning: {data.shape}")
                    
                    # Convert TSV to CSV and save
                    csv_output = os.path.join(self.output_dir, f"{Path(file).stem}.csv")
                    data.to_csv(csv_output)
                    print(f"Converted to CSV: {csv_output}")
                    
                    # Store processed data
                    self.adex_data[Path(file).stem] = data
                    all_gene_lists.append(set(data.index))
                    
                    # Generate distribution plot for this dataset
                    self.plot_distribution(data, Path(file).stem, "autoimmune")
                    
                except Exception as e:
                    print(f"Error processing {file}: {str(e)}")
        
        print("\nProcessing cardiovascular data...")
        # Process GDS data
        try:
            print("Processing GDS4719 data...")
            with open(self.gds_file) as f:
                lines = f.readlines()
            
            # Parse SOFT file
            print("\nParsing GDS4719 file...")
            data_start = False
            gene_ids = []
            data_lines = []
            column_headers = None
            
            for line in lines:
                # Skip empty lines
                if not line.strip():
                    continue
                
                # Look for the start of data section
                if line.startswith('!dataset_table_begin'):
                    data_start = True
                    continue
                
                # Look for the end of data section
                if line.startswith('!dataset_table_end'):
                    break
                
                # Skip other metadata lines
                if not data_start or line.startswith('!'):
                    continue
                
                parts = line.strip().split('\t')
                
                # First data line is the header
                if column_headers is None:
                    column_headers = parts[2:]  # Skip ID_REF and IDENTIFIER
                    continue
                
                try:
                    # Get gene identifier from IDENTIFIER column
                    gene_id = parts[1]  # IDENTIFIER column
                    
                    # Convert data values to float
                    values = []
                    for x in parts[2:]:  # Skip ID_REF and IDENTIFIER
                        try:
                            values.append(float(x))
                        except ValueError:
                            values.append(np.nan)
                    
                    if any(not np.isnan(v) for v in values):  # Only keep rows with some valid data
                        gene_ids.append(gene_id)
                        data_lines.append(values)
                except (ValueError, IndexError) as e:
                    print(f"Warning: Skipping malformed line: {str(e)}")
            
            gds_data = pd.DataFrame(data_lines, index=gene_ids)
            # Remove duplicate labels
            gds_data = gds_data.loc[~gds_data.index.duplicated(keep='first')]
            print(f"GDS4719 data shape: {gds_data.shape}")
            
            if not gds_data.empty:
                # Convert to CSV and save
                csv_output = os.path.join(self.output_dir, "GDS4719.csv")
                gds_data.to_csv(csv_output)
                print(f"Converted to CSV: {csv_output}")
                
                self.cardio_data['GDS4719'] = gds_data
                all_gene_lists.append(set(gds_data.index))
                
                # Generate distribution plot
                self.plot_distribution(gds_data, 'GDS4719', "cardiovascular")
            
        except Exception as e:
            print(f"Error processing GDS file: {str(e)}")
        
        # Process GSE data
        try:
            print("\nProcessing GSE66360 data...")
            # Read series matrix file
            with open(self.gse_file) as f:
                lines = f.readlines()
            
            data_start = 0
            gene_ids = []
            data_lines = []
            
            for i, line in enumerate(lines):
                if line.startswith('!series_matrix_table_begin'):
                    data_start = i + 2  # Skip header line
                    break
            
            for line in lines[data_start:]:
                if line.startswith('!series_matrix_table_end'):
                    break
                if line.startswith('!'):
                    continue
                    
                parts = line.strip().split('\t')
                gene_ids.append(parts[0].strip('"'))
                data_lines.append([float(x.strip('"')) if x.strip('"') != 'NA' 
                                else np.nan for x in parts[1:]])
            
            gse_data = pd.DataFrame(data_lines, index=gene_ids)
            # Remove duplicate labels
            gse_data = gse_data.loc[~gse_data.index.duplicated(keep='first')]
            print(f"GSE66360 data shape: {gse_data.shape}")
            
            if not gse_data.empty:
                # Convert to CSV and save
                csv_output = os.path.join(self.output_dir, "GSE66360.csv")
                gse_data.to_csv(csv_output)
                print(f"Converted to CSV: {csv_output}")
                
                self.cardio_data['GSE66360'] = gse_data
                all_gene_lists.append(set(gse_data.index))
                
                # Generate distribution plot
                self.plot_distribution(gse_data, 'GSE66360', "cardiovascular")
            
        except Exception as e:
            print(f"Error processing GSE file: {str(e)}")
        
        # Process additional cardiovascular .txt.gz datasets under dataset/
        try:
            print("\nScanning for additional cardiovascular .txt.gz files...")
            txt_gz_files = glob(os.path.join(self.data_dir, "**", "*.txt.gz"), recursive=True)
            # Heuristic: treat all found .txt.gz files as cardiovascular expression matrices
            for fpath in txt_gz_files:
                try:
                    fname = Path(fpath).stem.replace('.txt', '')
                    print(f"Processing {fname} (.txt.gz)...")
                    df = pd.read_csv(fpath, sep='\t', compression='gzip', index_col=0, comment='!')
                    # Clean
                    df = df.dropna(how='all')
                    df.index = df.index.astype(str)
                    df.index = df.index.str.split('.').str[0].str.upper()
                    df = df.loc[~df.index.duplicated(keep='first')]
                    print(f"Shape after cleaning: {df.shape}")
                    # Save CSV for training pipeline
                    csv_out = os.path.join(self.output_dir, f"{fname}.csv")
                    df.to_csv(csv_out)
                    print(f"Converted to CSV: {csv_out}")
                    # Store for union/common-genes computation and plots
                    self.cardio_data[fname] = df
                    all_gene_lists.append(set(df.index))
                    self.plot_distribution(df, fname, "cardiovascular")
                except Exception as inner_e:
                    print(f"Error processing {fpath}: {str(inner_e)}")
        except Exception as e:
            print(f"Error scanning .txt.gz files: {str(e)}")
        
        # Process and normalize gene IDs
        normalized_gene_lists = []
        gene_id_maps = []  # Store mapping between original and normalized IDs
        
        for dataset_genes in all_gene_lists:
            normalized = {}  # Use dict to maintain mapping
            for g in dataset_genes:
                if isinstance(g, (float, int)):
                    continue  # Skip numeric IDs
                
                try:
                    # Handle different gene ID formats
                    gene_id = str(g)
                    
                    # Remove version numbers (e.g., NM_001234.2 -> NM_001234)
                    gene_id = gene_id.split('.')[0]
                    
                    # Handle Ensembl IDs (e.g., ENSG00000123456)
                    if gene_id.startswith('ENSG'):
                        gene_id = gene_id.split('_')[0]
                    
                    # Convert to uppercase for consistency
                    gene_id = gene_id.upper()
                    
                    normalized[gene_id] = g  # Store mapping
                except (AttributeError, TypeError):
                    continue
            
            if normalized:
                normalized_gene_lists.append(set(normalized.keys()))
                gene_id_maps.append(normalized)
        
        if normalized_gene_lists:
            # Find common genes using normalized IDs
            self.common_genes = set.intersection(*normalized_gene_lists)
            print(f"\nFound {len(self.common_genes)} common genes across all datasets")
            
            # If no common genes found, try finding genes present in majority of datasets
            if not self.common_genes:
                print("\nWarning: No common genes found. Using genes present in majority of datasets...")
                all_genes = set().union(*normalized_gene_lists)
                gene_counts = {gene: sum(1 for genes in normalized_gene_lists if gene in genes)
                             for gene in all_genes}
                
                # Find genes present in at least 60% of datasets
                threshold = max(int(0.6 * len(normalized_gene_lists)), 2)
                self.common_genes = {gene for gene, count in gene_counts.items()
                                   if count >= threshold}
                print(f"Found {len(self.common_genes)} genes present in at least 60% of datasets")
                
                # Print some example common genes if found
                if self.common_genes:
                    print("\nExample common genes:")
                    for gene in list(self.common_genes)[:10]:
                        print(f"- {gene}")
        
        # Save processed data with common genes
        self.save_processed_data()
        
        # Generate summary statistics and plots
        self.generate_analysis_report()
    
    def generate_analysis_report(self):
        """Generate comprehensive analysis report"""
        report = []
        report.append("Gene Expression Data Analysis Report")
        report.append("=================================\n")
        
        # Dataset statistics
        report.append("Dataset Statistics:")
        report.append("-----------------")
        for name, data in self.adex_data.items():
            report.append(f"\n{name}:")
            report.append(f"Samples: {data.shape[1]}")
            report.append(f"Genes: {data.shape[0]}")
            report.append(f"Missing values: {data.isna().sum().sum()}")
            report.append(f"Mean expression: {data.mean().mean():.2f}")
            report.append(f"Std expression: {data.std().mean():.2f}")
        
        for name, data in self.cardio_data.items():
            report.append(f"\n{name}:")
            report.append(f"Samples: {data.shape[1]}")
            report.append(f"Genes: {data.shape[0]}")
            report.append(f"Missing values: {data.isna().sum().sum()}")
            report.append(f"Mean expression: {data.mean().mean():.2f}")
            report.append(f"Std expression: {data.std().mean():.2f}")
            
        # Common genes analysis
        report.append("\nCommon Genes Analysis:")
        report.append("-------------------")
        report.append(f"Total common genes: {len(self.common_genes)}")
        
        # Sample counts
        total_samples = (sum(d.shape[1] for d in self.adex_data.values()) +
                        sum(d.shape[1] for d in self.cardio_data.values()))
        report.append(f"\nTotal samples: {total_samples}")
        
        # Write report
        with open(os.path.join(self.output_dir, "analysis_report.txt"), 'w') as f:
            f.write('\n'.join(report))
        
        print("\nAnalysis report generated. Check 'analysis_report.txt' for details.")
    
    def save_processed_data(self):
        """Save processed data with common genes"""
        print("\nSaving processed data...")
        
        # Save autoimmune data
        for name, data in self.adex_data.items():
            try:
                common_data = data.reindex(list(self.common_genes))
                output_file = os.path.join(self.output_dir, f"processed_{name}.npz")
                
                # Convert data to numpy array and ensure it's 2D (features x samples)
                data_array = common_data.values.astype(float)
                # Ensure the array is 2D with shape (features x samples)
                if len(data_array.shape) == 1:
                    data_array = data_array.reshape(-1, 1)
                elif len(data_array.shape) == 2 and data_array.shape[0] < data_array.shape[1]:
                    # If samples are in rows, transpose to get features in rows
                    data_array = data_array.T
                
                np.savez(output_file,
                        data=data_array,
                        feature_names=common_data.index.values)
                print(f"Saved {output_file} with shape {data_array.shape}")
            except Exception as e:
                print(f"Error saving {name}: {str(e)}")
        
        # Save cardiovascular data
        for name, data in self.cardio_data.items():
            try:
                # Remove duplicate labels before reindexing
                data = data.loc[~data.index.duplicated(keep='first')]
                common_data = data.reindex(list(self.common_genes))
                # Drop rows that couldn't be matched
                common_data = common_data.dropna(how='all')
                output_file = os.path.join(self.output_dir, f"processed_{name}.npz")
                
                # Convert data to numpy array and ensure it's 2D (features x samples)
                data_array = common_data.values.astype(float)
                # Ensure the array is 2D with shape (features x samples)
                if len(data_array.shape) == 1:
                    data_array = data_array.reshape(-1, 1)
                elif len(data_array.shape) == 2 and data_array.shape[0] < data_array.shape[1]:
                    # If samples are in rows, transpose to get features in rows
                    data_array = data_array.T
                
                np.savez(output_file,
                        data=data_array,
                        feature_names=common_data.index.values)
                print(f"Saved {output_file} with shape {data_array.shape}")
            except Exception as e:
                print(f"Error saving {name}: {str(e)}")

def main():
    parser = argparse.ArgumentParser(description="Gene Expression Preprocessing")
    parser.add_argument("--cardio-only", action="store_true", help="Process only cardiovascular datasets")
    args = parser.parse_args()
    
    preprocessor = GeneExpressionPreprocessor(cardio_only=args.cardio_only)
    preprocessor.process_and_analyze_data()

if __name__ == "__main__":
    main()