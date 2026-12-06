# Historical exploratory analysis; repeated sections and target leakage remain.
# Not a validated prediction pipeline. See README for limitations.
# Set RAWG_API_KEY before running; API terms and request limits apply.

library(httr)
library(jsonlite)
library(dplyr)
library(ggplot2)
library(tidyr)
library(stringr)
library(randomForest)
library(corrplot)
library(text2vec)
library(arules)
library(arulesViz)
library(caret)
library(e1071)
library(purrr)
library(forcats)

# 🔑 API 키 설정
api_key <- Sys.getenv("RAWG_API_KEY")

# 🔁 RAWG API 요청 함수 정의
get_rawg_games <- function(page = 1) {
  url <- paste0("https://api.rawg.io/api/games?key=", api_key, "&page=", page, "&page_size=40")
  Sys.sleep(0.2)
  tryCatch({
    res <- GET(url)
    if (status_code(res) != 200) return(NULL)
    content <- fromJSON(content(res, "text", encoding = "UTF-8"))
    return(content$results)
  }, error = function(e) {
    message("Error on page ", page, ": ", conditionMessage(e))
    return(NULL)
  })
}

# 🔽 500페이지 × 40개 = 약 10,000개 게임 데이터 수집
pages <- lapply(1:500, function(i) {
  message("Fetching page ", i)
  get_rawg_games(i)
})

all_games <- bind_rows(pages)

# 📊 EDA: 기본 정보 출력
print(names(all_games))

zero_counts <- data.frame(
  rating_zero = sum(all_games$rating == 0, na.rm = TRUE),
  added_zero = sum(all_games$added == 0, na.rm = TRUE),
  ratings_count_zero = sum(all_games$ratings_count == 0, na.rm = TRUE),
  playtime_zero = sum(all_games$playtime == 0, na.rm = TRUE)
)

print(zero_counts)

# 🔢 수치형 변수 분포 확인
num_vars <- all_games %>%
  select(rating, ratings_count, added, playtime, metacritic) %>%
  mutate(across(everything(), as.numeric))

num_vars_long <- pivot_longer(num_vars, everything(), names_to = "variable", values_to = "value")

ggplot(num_vars_long, aes(x = value)) +
  geom_histogram(bins = 40, fill = "skyblue", color = "black") +
  facet_wrap(~ variable, scales = "free", ncol = 2) +
  theme_minimal()

# 🎮 장르 조합 및 신박함 지표 생성
genre_combo_df <- all_games %>%
  filter(!is.na(genres)) %>%
  mutate(genre_combo = sapply(genres, function(g) {
    if (is.data.frame(g)) paste(sort(g$name), collapse = "+") else NA_character_
  })) %>%
  filter(!is.na(genre_combo)) %>%
  mutate(n_genres = str_count(genre_combo, "\\+") + 1)

# 📊 장르 조합별 통계 집계
combo_success <- genre_combo_df %>%
  group_by(genre_combo) %>%
  summarise(avg_rating = mean(rating, na.rm = TRUE),
            avg_added = mean(added, na.rm = TRUE),
            avg_playtime = mean(playtime, na.rm = TRUE),
            avg_ratings_count = mean(ratings_count, na.rm = TRUE),
            count = n(),
            n_genres = first(n_genres)) %>%
  filter(count >= 5) %>%
  mutate(novelty_score = (1 / count) * log1p(n_genres))

# 📍 A. 신박함 vs 관심도 (x축: 평균 평점)
ggplot(combo_success, aes(x = avg_rating, y = avg_added, color = novelty_score)) +
  geom_point(alpha = 0.7) +
  scale_color_gradient(low = "blue", high = "red") +
  labs(title = "장르 조합 신박함에 따른 관심도",
       x = "평균 유저 평점", y = "평균 추가 수 (added)",
       size = "평균 평점 수", color = "신박함 점수") +
  theme_minimal()

# 📍 B. 신박함 vs 플레이타임 (x축: 평균 평점)
combo_success %>%
  filter(avg_playtime <= 20) %>%
  ggplot(aes(x = avg_rating, y = avg_playtime, color = novelty_score)) +
  geom_point(alpha = 0.7) +
  scale_color_gradient(low = "blue", high = "red") +
  labs(
    title = "장르 조합 신박함에 따른 플레이 시간",
    x = "평균 유저 평점",
    y = "평균 플레이타임 (시간)",
    color = "신박함 점수"
  ) +
  theme_minimal()

# ✅ 성공 예측 모델: 조건 완화 적용 (기존 조건이 너무 빡셌음)
combo_model <- combo_success %>%
  mutate(success = ifelse(avg_rating >= 3.5 & avg_playtime >= 5 & avg_added >= 1000, 1, 0)) %>%
  select(success, avg_rating, avg_playtime, avg_added, avg_ratings_count, novelty_score, n_genres)

set.seed(42)
success_model <- randomForest(as.factor(success) ~ ., data = combo_model, ntree = 100)
print(success_model)

###############################################################################################

# 🔢 거래 데이터 정의 (T1 ~ T10)
genre_combo <- list(
  c("Action", "Adventure"),        # T1
  c("Action", "RPG"),              # T2
  c("Indie", "Casual"),            # T3
  c("Action", "Adventure", "RPG"), # T4
  c("Strategy", "Simulation"),     # T5
  c("RPG", "Adventure"),           # T6
  c("Action", "Indie"),            # T7
  c("Casual", "Puzzle"),           # T8
  c("Action", "Adventure"),        # T9
  c("Indie", "Simulation")         # T10
)

# 🧾 거래 데이터를 트랜잭션 형식으로 변환
genre_trans <- as(genre_combo, "transactions")

# 📈 연관 규칙 생성
rules <- apriori(
  genre_trans,
  parameter = list(supp = 0.1, conf = 0.5, minlen = 2)
)

# 📋 생성된 연관 규칙 요약
inspect(sort(rules, by = "lift"))


# 상위 20개 연관 규칙
# 연관 규칙 생성 (지지도와 신뢰도 조건 완화)
rules <- apriori(
  genre_trans,
  parameter = list(supp = 0.01, conf = 0.2, minlen = 2)
)

# lift NA인 경우 0으로 대체 (시각화 가능하게)
quality(rules)$lift[is.na(quality(rules)$lift)] <- 0

# 상위 20개 규칙 (lift 기준이지만, 20개가 안 되더라도 NA 제거 안 함)
top_rules <- sort(rules, by = "lift")[1:min(20, length(rules))]

# 규칙 라벨 추출
rule_labels <- labels(top_rules, ruleSep = " → ")

# 데이터 프레임으로 변환
df <- data.frame(
  rule = factor(rule_labels, levels = rule_labels[order(quality(top_rules)$lift)]),
  lift = quality(top_rules)$lift,
  confidence = quality(top_rules)$confidence,
  support = quality(top_rules)$support
)

# 막대 그래프 시각화
ggplot(df, aes(x = rule, y = lift)) +
  geom_bar(stat = "identity", fill = "darkorange") +
  coord_flip() +
  labs(title = "상위 20개 연관 규칙 (Lift 기준)",
       x = "연관 규칙", y = "Lift (향상도)") +
  theme_minimal() +
  geom_text(aes(label = round(lift, 2)), hjust = -0.1, size = 3)

################################################################################################

#genre_combo 생성
all_games <- all_games %>%
  mutate(genre_combo = sapply(genres, function(g) {
    if (is.data.frame(g)) paste(sort(g$name), collapse = "+") else NA_character_
  }))

#genre_combo별 통계 집계
combo_success <- all_games %>%
  filter(!is.na(genre_combo)) %>%
  group_by(genre_combo) %>%
  summarise(
    avg_rating = mean(rating, na.rm = TRUE),
    avg_added = mean(added, na.rm = TRUE),
    avg_playtime = mean(playtime, na.rm = TRUE),
    avg_ratings_count = mean(ratings_count, na.rm = TRUE),
    count = n(),
    n_genres = str_count(genre_combo, "\\+") + 1
  ) %>%
  filter(count >= 5) %>%
  mutate(novelty_score = (1 / count) * log1p(n_genres))

###################################################################################

#ppt 9, 10 페이지 부분
#combo_success 중복값, 공란 제거
combo_success <- combo_success %>%
  distinct()

combo_success <- combo_success[-1, ]

model_data <- combo_success %>%
  mutate(
    novelty_score = as.numeric(novelty_score),
    avg_added = as.numeric(avg_added)
  ) %>%
  filter(!is.na(novelty_score), !is.na(avg_added)) %>%
  mutate(
    novelty_norm = (novelty_score - min(novelty_score)) / (max(novelty_score) - min(novelty_score)),
    added_norm = (avg_added - min(avg_added)) / (max(avg_added) - min(avg_added))
  )
#수정한거 
model_data_clean <- model_data %>%
  select(genre_combo, novelty_norm, added_norm) %>%
  filter(is.finite(novelty_norm), is.finite(added_norm)) %>%
  distinct()

minmax_norm <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (diff(rng) == 0) return(rep(0, length(x)))
  return((x - rng[1]) / diff(rng))
}

model_scaled <- model_data %>%
  mutate(
    novelty_norm = minmax_norm(novelty_score),
    added_norm = minmax_norm(avg_added)
  )

model_scaled <- model_scaled %>%
  ungroup() %>%
  mutate(
    novelty_norm = minmax_norm(novelty_score),
    added_norm = minmax_norm(avg_added)
  )
kmeans_result <- kmeans(model_scaled %>% select(novelty_norm, added_norm), centers = 3)
model_scaled$cluster <- as.factor(kmeans_result$cluster)

model_data$cluster <- as.factor(kmeans_result$cluster[match(
  paste(model_data$novelty_norm, model_data$added_norm),
  paste(model_data_clean$novelty_norm, model_data_clean$added_norm)
)])

set.seed(123)
model_data$cluster <- as.factor(kmeans_result$cluster[match(
  paste(model_data$novelty_norm, model_data$added_norm),
  paste(model_data_clean$novelty_norm, model_data_clean$added_norm)
)])
table(model_data$cluster)

model_data %>%
  group_by(cluster) %>%
  summarise(
    count = n(),
    mean_novelty = mean(novelty_score),
    mean_added = mean(avg_added)
  )


ggplot(model_scaled, aes(x = novelty_score, y = avg_added, color = cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(title = "클러스터별 신박함 vs 관심도", x = "신박함 (novelty_score)", y = "관심도 (avg_added)") +
  theme_minimal()



mean_added <- mean(model_data$avg_added, na.rm = TRUE)

model_data <- model_data %>%
  mutate(
    success = ifelse(avg_added >= mean_added, "성공", "실패"),
    success = as.factor(success)
  )
#예측 모델
set.seed(123)
train_idx <- sample(nrow(model_data), 0.8 * nrow(model_data))
train_data <- model_data[train_idx, ]
test_data <- model_data[-train_idx, ]

rf_model <- randomForest(success ~ novelty_score + avg_added, data = train_data)

predicted_success <- predict(rf_model, newdata = test_data)

table(
  예측 = predicted_success,
  결과 = test_data$success
)

# 전체 코드

library(httr)
library(jsonlite)
library(dplyr)
library(ggplot2)
library(tidyr)
library(stringr)
library(randomForest)
library(corrplot)
library(text2vec)
library(arules)
library(arulesViz)
library(caret)
library(e1071)
library(purrr)
library(forcats)

# 🔑 API 키 설정
api_key <- Sys.getenv("RAWG_API_KEY")

# 🔁 RAWG API 요청 함수 정의
get_rawg_games <- function(page = 1) {
  url <- paste0("https://api.rawg.io/api/games?key=", api_key, "&page=", page, "&page_size=40")
  Sys.sleep(0.2)
  tryCatch({
    res <- GET(url)
    if (status_code(res) != 200) return(NULL)
    content <- fromJSON(content(res, "text", encoding = "UTF-8"))
    return(content$results)
  }, error = function(e) {
    message("Error on page ", page, ": ", conditionMessage(e))
    return(NULL)
  })
}

# 🔽 500페이지 × 40개 = 약 20,000개 게임 데이터 수집
pages <- lapply(1:500, function(i) {
  message("Fetching page ", i)
  get_rawg_games(i)
})

all_games <- bind_rows(pages)

cat("\n📌 변수 목록:\n")

# 변수들에서 값이 0인 경우의 수 계산
zero_counts <- data.frame(
  rating_zero = sum(all_games$rating == 0, na.rm = TRUE),
  added_zero = sum(all_games$added == 0, na.rm = TRUE),
  ratings_count_zero = sum(all_games$ratings_count == 0, na.rm = TRUE),
  playtime_zero = sum(all_games$playtime == 0, na.rm = TRUE)
)

print(zero_counts)

# 🔢 수치형 변수 분포 확인
num_vars <- all_games %>%
  select(rating, ratings_count, added, playtime, metacritic) %>%
  mutate(across(everything(), as.numeric))

num_vars_long <- pivot_longer(num_vars, everything(), names_to = "variable", values_to = "value")

ggplot(num_vars_long, aes(x = value)) +
  geom_histogram(bins = 40, fill = "skyblue", color = "black") +
  facet_wrap(~ variable, scales = "free", ncol = 2) +
  theme_minimal()

# 🎮 장르 조합 및 신박함 지표 생성
genre_combo_df <- all_games %>%
  filter(!is.na(genres)) %>%
  mutate(genre_combo = sapply(genres, function(g) {
    if (is.data.frame(g)) paste(sort(g$name), collapse = "+") else NA_character_
  })) %>%
  filter(!is.na(genre_combo)) %>%
  mutate(n_genres = str_count(genre_combo, "\\+") + 1)

# 📊 장르 조합별 통계 집계
combo_success <- genre_combo_df %>%
  group_by(genre_combo) %>%
  summarise(avg_rating = mean(rating, na.rm = TRUE),
            avg_added = mean(added, na.rm = TRUE),
            avg_playtime = mean(playtime, na.rm = TRUE),
            avg_ratings_count = mean(ratings_count, na.rm = TRUE),
            count = n(),
            n_genres = first(n_genres)) %>%
  filter(count >= 5) %>%
  mutate(novelty_score = (1 / count) * log1p(n_genres))

# 📍 A. 신박함 vs 관심도 (x축: 평균 평점)
ggplot(combo_success, aes(x = avg_rating, y = avg_added, color = novelty_score)) +
  geom_point(alpha = 0.7) +
  scale_color_gradient(low = "blue", high = "red") +
  labs(title = "장르 조합 신박함에 따른 관심도",
       x = "평균 유저 평점", y = "평균 추가 수 (added)",
       size = "평균 평점 수", color = "신박함 점수") +
  theme_minimal()

# 📍 B. 신박함 vs 플레이타임 (x축: 평균 평점)
combo_success %>%
  filter(avg_playtime <= 20) %>%
  ggplot(aes(x = avg_rating, y = avg_playtime, color = novelty_score)) +
  geom_point(alpha = 0.7) +
  scale_color_gradient(low = "blue", high = "red") +
  labs(
    title = "장르 조합 신박함에 따른 플레이 시간",
    x = "평균 유저 평점",
    y = "평균 플레이타임 (시간)",
    color = "신박함 점수"
  ) +
  theme_minimal()

# ✅ 성공 예측 모델: 조건 완화 적용 (기존 조건이 너무 빡셌음)
combo_model <- combo_success %>%
  mutate(success = ifelse(avg_rating >= 3.5 & avg_playtime >= 5 & avg_added >= 1000, 1, 0)) %>%
  select(success, avg_rating, avg_playtime, avg_added, avg_ratings_count, novelty_score, n_genres)

set.seed(42)
success_model <- randomForest(as.factor(success) ~ ., data = combo_model, ntree = 100)
print(success_model)

###############################################################################################

# 🔢 거래 데이터 정의 (T1 ~ T10)
# - 각 트랜잭션은 하나의 게임을 의미하고, 그 게임이 어떤 장르를 포함하고 있는지를 리스트로 표현함
# - 총 10개의 예시 게임 데이터 (genre_combo 리스트)를 사용
genre_combo <- list(
  c("Action", "Adventure"),        # T1: 액션 + 어드벤처
  c("Action", "RPG"),              # T2: 액션 + RPG
  c("Indie", "Casual"),            # T3: 인디 + 캐주얼
  c("Action", "Adventure", "RPG"), # T4: 액션 + 어드벤처 + RPG
  c("Strategy", "Simulation"),     # T5 전략 + 시뮬레이션
  c("RPG", "Adventure"),           # T6: RPG + 어드벤처
  c("Action", "Indie"),            # T7: 액션 + 인디
  c("Casual", "Puzzle"),           # T8: 캐주얼 + 퍼즐
  c("Action", "Adventure"),        # T9: 액션 + 어드벤처 (중복 테스트용)
  c("Indie", "Simulation")         # T10: 인디 + 시뮬레이션
)

# 🧾 거래 데이터를 트랜잭션 형식으로 변환
# - arules 패키지의 연관 규칙 분석은 transactions 형식의 데이터만 처리 가능
# - 리스트를 transaction 객체로 변환
genre_trans <- as(genre_combo, "transactions")

# 📈 연관 규칙 생성 (1차: 상대적으로 엄격한 조건으로 생성)
# - 최소 지지도(support) = 0.1 (10% 이상 등장해야 함)
# - 최소 신뢰도(confidence) = 0.5 (조건을 만족하면 결과가 50% 이상 발생해야 함)
# - 최소 항목 수(minlen) = 2 (단일 장르가 아닌 조합만 분석)
rules <- apriori(
  genre_trans,
  parameter = list(supp = 0.1, conf = 0.5, minlen = 2)
)

# 📋 생성된 연관 규칙 요약 출력
# - lift 기준 정렬하여 규칙을 확인
inspect(sort(rules, by = "lift"))


# 🛠 상위 20개 연관 규칙 재생성 (조건 완화)
# - 실제 데이터에서 더 많은 규칙을 확보하기 위해 support/confidence 기준을 낮춤
rules <- apriori(
  genre_trans,
  parameter = list(supp = 0.01, conf = 0.2, minlen = 2)
)

# 💡 lift 값이 NA인 경우 0으로 대체 (시각화 시 오류 방지)
quality(rules)$lift[is.na(quality(rules)$lift)] <- 0

# 🥇 lift 기준 상위 20개 규칙 추출
# - lift: 두 항목이 우연히 함께 나올 확률보다 얼마나 자주 함께 등장하는지 측정
# - 값이 클수록 더 강한 연관성 의미
top_rules <- sort(rules, by = "lift")[1:min(20, length(rules))]

# 🏷 규칙 라벨 추출 (LHS → RHS 형식으로 보기 쉽게 출력)
rule_labels <- labels(top_rules, ruleSep = " → ")

# 📊 연관 규칙을 시각화하기 위해 데이터프레임으로 변환
df <- data.frame(
  rule = factor(rule_labels, levels = rule_labels[order(quality(top_rules)$lift)]),
  lift = quality(top_rules)$lift,
  confidence = quality(top_rules)$confidence,
  support = quality(top_rules)$support
)

# 📈 막대 그래프 시각화 (lift 기준 정렬)
ggplot(df, aes(x = rule, y = lift)) +
  geom_bar(stat = "identity", fill = "darkorange") +
  coord_flip() +
  labs(title = "상위 20개 연관 규칙 (Lift 기준)",
       x = "연관 규칙", y = "Lift (향상도)") +
  theme_minimal() +
  geom_text(aes(label = round(lift, 2)), hjust = -0.1, size = 3)

################################################################################################

# 🎮 장르 조합(genre_combo) 생성
# - 'genres' 컬럼은 각 게임에 대한 장르 정보 (데이터프레임 형태)
# - 장르 이름들을 알파벳순으로 정렬 후 '+'로 연결하여 하나의 문자열로 표현
#   예: "Action+Adventure+RPG"
all_games <- all_games %>%
  mutate(genre_combo = sapply(genres, function(g) {
    if (is.data.frame(g)) paste(sort(g$name), collapse = "+") else NA_character_
  }))

# 📊 genre_combo 단위로 통계 집계
# - 유효한 장르 조합만 필터링하고, 같은 조합끼리 평균 및 빈도 계산
combo_success <- all_games %>%
  filter(!is.na(genre_combo)) %>%                                  # NA 값이 아닌 조합만 사용
  group_by(genre_combo) %>%                                        # 동일한 장르 조합 기준 그룹화
  summarise(
    avg_rating = mean(rating, na.rm = TRUE),                       # 평균 유저 평점
    avg_added = mean(added, na.rm = TRUE),                         # 평균 추가 수 (관심도 지표)
    avg_playtime = mean(playtime, na.rm = TRUE),                   # 평균 플레이 시간
    avg_ratings_count = mean(ratings_count, na.rm = TRUE),         # 평균 평점 참여 수
    count = n(),                                                   # 해당 조합의 게임 수
    n_genres = str_count(genre_combo, "\\+") + 1                   # 포함된 장르 개수 계산 (+ 개수 + 1)
  ) %>%
  filter(count >= 5) %>%                                           # 너무 드문 조합(5개 미만)은 제거 → 신뢰도 확보
  mutate(novelty_score = (1 / count) * log1p(n_genres))
# 신박함(novelty_score) 계산:
#   - 자주 나오는 조합은 점수를 낮게
#   - 많은 장르가 결합된 조합은 점수를 높게
#   - log1p는 log(1 + x)로서 안정성을 높이는 함수
###################################################################################

#ppt 9, 10 페이지 부분
# 📊 combo_success 데이터의 중복 제거
combo_success <- combo_success %>%
  distinct()

# 첫 번째 행 제거 (잘못된 행 제거 또는 index 문제일 수 있음)
combo_success <- combo_success[-1, ]

# 클러스터링용 데이터 준비
model_data <- combo_success %>%
  mutate(
    novelty_score = as.numeric(novelty_score), # 신박함 점수를 숫자로 변환
    avg_added = as.numeric(avg_added)          # 평균 관심도(added)를 숫자로 변환
  ) %>%
  filter(!is.na(novelty_score), !is.na(avg_added)) %>%    # 결측치 제거
  mutate(
    novelty_norm = (novelty_score - min(novelty_score)) / (max(novelty_score) - min(novelty_score)),
    added_norm = (avg_added - min(avg_added)) / (max(avg_added) - min(avg_added))
  )
# 정규화된 값만 뽑아서 distinct 처리한 클린 데이터
model_data_clean <- model_data %>%
  select(genre_combo, novelty_norm, added_norm) %>%
  filter(is.finite(novelty_norm), is.finite(added_norm)) %>%
  distinct()

# ✅ min-max 정규화 함수 정의 (값이 모두 같을 경우 0으로 대체)
minmax_norm <- function(x) {
  rng <- range(x, na.rm = TRUE)
  if (diff(rng) == 0) return(rep(0, length(x)))
  return((x - rng[1]) / diff(rng))
}

model_scaled <- model_data %>%
  mutate(
    novelty_norm = minmax_norm(novelty_score),
    added_norm = minmax_norm(avg_added)
  )
# 📊 model_data에 다시 한 번 정규화 적용 (혹시나 대비해서 재정규화)
model_scaled <- model_scaled %>%
  ungroup() %>%
  mutate(
    novelty_norm = minmax_norm(novelty_score),
    added_norm = minmax_norm(avg_added)
  )

# 🔁 K-means 클러스터링 수행 (클러스터 수 = 3)
kmeans_result <- kmeans(model_scaled %>% select(novelty_norm, added_norm), centers = 3)

# 🔁 클러스터 결과를 model_scaled에 부여
model_scaled$cluster <- as.factor(kmeans_result$cluster)

# 📌 model_data에 클러스터 번호 매칭 (정규화 값 기준으로 위치 찾기)
model_data$cluster <- as.factor(kmeans_result$cluster[match(
  paste(model_data$novelty_norm, model_data$added_norm),             # 원래 model_data의 정규화된 좌표
  paste(model_data_clean$novelty_norm, model_data_clean$added_norm) # 클러스터링에 사용된 좌표
)])

# 📌 재현성 확보 (set.seed)
set.seed(123)
model_data$cluster <- as.factor(kmeans_result$cluster[match(
  paste(model_data$novelty_norm, model_data$added_norm),
  paste(model_data_clean$novelty_norm, model_data_clean$added_norm)
)])
# ✅ 각 클러스터별 개수 확인
table(model_data$cluster)

# 📊 각 클러스터별 평균 신박함, 평균 관심도 출력
model_data %>%
  group_by(cluster) %>%
  summarise(
    count = n(),
    mean_novelty = mean(novelty_score),
    mean_added = mean(avg_added)
  )

# 📈 클러스터 시각화: 신박함 vs 관심도 산점도
ggplot(model_scaled, aes(x = novelty_score, y = avg_added, color = cluster)) +
  geom_point(alpha = 0.7, size = 2) +
  labs(title = "클러스터별 신박함 vs 관심도", x = "신박함 (novelty_score)", y = "관심도 (avg_added)") +
  theme_minimal()



mean_added <- mean(model_data$avg_added, na.rm = TRUE)

model_data <- model_data %>%
  mutate(
    success = ifelse(avg_added >= mean_added, "성공", "실패"),
    success = as.factor(success)
  )
#예측 모델
set.seed(123)
train_idx <- sample(nrow(model_data), 0.8 * nrow(model_data))
train_data <- model_data[train_idx, ]
test_data <- model_data[-train_idx, ]

rf_model <- randomForest(success ~ novelty_score + avg_added, data = train_data)

predicted_success <- predict(rf_model, newdata = test_data)

table(
  예측 = predicted_success,
  결과 = test_data$success
)