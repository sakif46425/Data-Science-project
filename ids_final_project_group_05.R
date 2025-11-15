# ==========================================
# Load Required Libraries
# ==========================================
library(readr)         
library(tm)            
library(textclean)     
library(textstem)      
library(tokenizers)    
library(stringr)       
library(hunspell)      
library(dplyr)         
library(SnowballC)
library(slam)          
library(cluster)      
library(dbscan)
library(ggplot2)       



# ==========================================
# Load Dataset
# ==========================================
data_path <- "E:/Summer semester 24-25/01022 - INTRODUCTION TO DATA SCIENCE [B]/Final/Project/Final Project/ids_final_dataset_sample_group_05.csv"
reviews_df <- read_csv(data_path)

# Check column names
print(colnames(reviews_df))

# Assuming the review column is named 'Review'
reviews <- reviews_df$Review



# ==========================================
# Text Cleaning Function
# ==========================================
clean_text <- function(text) {
  text <- tolower(text)                             
  text <- replace_contraction(text)                 
  text <- replace_emoji(text)                       
  text <- replace_emoticon(text)                    
  text <- str_replace_all(text, "[^a-z\\s]", " ")   
  text <- str_squish(text)                          
  return(text)
}



# Apply cleaning
reviews_clean <- sapply(reviews, clean_text)



# Tokenization
tokens <- tokenize_words(reviews_clean)



# Stop Words Removal
tokens_nostop <- lapply(tokens, function(x) setdiff(x, stopwords("en")))



# Stemming + Lemmatization
tokens_stemmed <- lapply(tokens_nostop, wordStem, language = "en")
tokens_lemmatized <- lapply(tokens_stemmed, lemmatize_words)



# Spell Checking and Correction
correct_spelling <- function(words) {
  sapply(words, function(w) {
    if (!hunspell_check(w)) {
      suggestions <- hunspell_suggest(w)[[1]]
      if (length(suggestions) > 0) return(suggestions[1])
    }
    return(w)
  })
}

tokens_corrected <- lapply(tokens_lemmatized, correct_spelling)



# Show sample output
cat(" Original Review:\n", reviews[1], "\n\n")
cat(" Cleaned Text:\n", reviews_clean[1], "\n\n")
cat(" Final Tokens:\n")
print(tokens_corrected[[1]])



# ==========================================
# Corpus + TF-IDF
# ==========================================
cleaned_text <- sapply(tokens_corrected, function(x) paste(x, collapse = " "))
corpus <- VCorpus(VectorSource(cleaned_text))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removeWords, stopwords("en"))
corpus <- tm_map(corpus, stripWhitespace)

dtm <- DocumentTermMatrix(corpus)
tfidf <- weightTfIdf(dtm)
tfidf_matrix <- as.matrix(tfidf)

cat("TF-IDF Matrix Dimensions:\n")
print(dim(tfidf_matrix))

cat("\n Sample TF-IDF Values:\n")
print(tfidf_matrix[1, 1:10])



# ==========================================
# Dimensionality Reduction (Remove Sparse Terms)
# ==========================================
dtm_sparse <- removeSparseTerms(dtm, 0.98)
tfidf_sparse <- weightTfIdf(dtm_sparse)
tfidf_matrix <- as.matrix(tfidf_sparse)



# ==========================================
# PCA (for Clustering)
# ==========================================
pca <- prcomp(tfidf_matrix, scale. = TRUE)
pca_data <- pca$x[, 1:20]  # Use first 20 PCs



# ==========================================
# K-Means Clustering
# ==========================================
set.seed(123)
k <- 5
kmeans_result <- kmeans(pca_data, centers = k)
reviews_df$KMeans_Cluster <- kmeans_result$cluster

cat("K-Means Cluster Counts:\n")
print(table(reviews_df$KMeans_Cluster))

cat("\n Sample Reviews from Cluster 1:\n")
print(head(reviews_df$Review[reviews_df$KMeans_Cluster == 1], 3))



# PCA Plot for K-Means
pca_kmeans <- data.frame(PC1 = pca$x[,1], PC2 = pca$x[,2], Cluster = factor(kmeans_result$cluster))
dev.new()
ggplot(pca_kmeans, aes(x = PC1, y = PC2, color = Cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(title = " K-Means Clustering (PCA Projection)",
       x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")



# ==========================================
# Hierarchical Clustering
# ==========================================
dist_matrix <- dist(tfidf_matrix, method = "euclidean")
hc <- hclust(dist_matrix, method = "ward.D2")

dev.new()
plot(hc, labels = FALSE, hang = -1, main = "📈 Hierarchical Clustering Dendrogram")

reviews_df$Hierarchical_Cluster <- cutree(hc, k = k)
cat("Hierarchical Cluster Counts:\n")
print(table(reviews_df$Hierarchical_Cluster))

pca_hc <- data.frame(PC1 = pca$x[,1], PC2 = pca$x[,2], Cluster = factor(reviews_df$Hierarchical_Cluster))
dev.new()
ggplot(pca_hc, aes(x = PC1, y = PC2, color = Cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(title = " Hierarchical Clustering (PCA Projection)",
       x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")



# ==========================================
# DBSCAN Clustering
# ==========================================
scaled_data <- scale(tfidf_matrix)
dbscan_result <- dbscan(scaled_data, eps = 0.8, minPts = 5)
reviews_df$DBSCAN_Cluster <- dbscan_result$cluster

cat("BSCAN Cluster Counts:\n")
print(table(reviews_df$DBSCAN_Cluster))

pca_dbscan <- data.frame(PC1 = pca$x[,1], PC2 = pca$x[,2], Cluster = factor(dbscan_result$cluster))
dev.new()
ggplot(pca_dbscan, aes(x = PC1, y = PC2, color = Cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(title = "DBSCAN Clustering (PCA Projection)",
       x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")




# ==========================================
# Final Interpretation
# ==========================================
cat("\n==============================\n")
cat(" FINAL CLUSTERING SUMMARY & INTERPRETATION\n")
cat("==============================\n\n")
cat(" K-Means found", length(unique(kmeans_result$cluster)), "clusters.\n")
cat(" Hierarchical Clustering produced", length(unique(reviews_df$Hierarchical_Cluster)), "clusters.\n")
cat(" DBSCAN found", length(unique(dbscan_result$cluster)) - (0 %in% dbscan_result$cluster), "dense clusters and", sum(dbscan_result$cluster == 0), "noise points.\n\n")

cat(" Interpretation:\n")
cat("- PCA visualizations show that clusters are reasonably well-separated.\n")
cat("- K-Means is good for partitioning into a fixed number of clusters, ideal for segmentation.\n")
cat("- Hierarchical clustering is useful for visualizing nested group relationships.\n")
cat("- DBSCAN identified noise/outlier reviews, which might represent unusual experiences.\n")
cat("- Overall, these results can be used to group reviews by sentiment or topic, helping hotels improve targeted areas.\n")




