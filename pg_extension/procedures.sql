-- The procedures of TRAILS. Each reads rows of the table <dataset>_train and hands them, as one mini-batch
-- in JSON, to a function of the extension (src/lib.rs). The two that train inside the database also read the
-- rows to validate on, from <dataset>_valid. docker/db.sh loads this file.
--
--   model_selection_end2end        both phases inside the database, for a time budget
--   model_selection_workloads      both phases inside the database, for given N and K
--   model_selection_end2end_gpu    filtering inside the database, refinement by the refinement service, for a time budget
--   model_selection_workloads_gpu  the same, for given N and K
--   model_selection_steps          one step at a time: profiling, coordinator, filtering phase
--
-- Arguments: the dataset (frappe, uci_diabetes or criteo), the columns to use (the label last), then the time
-- budget in seconds or N (models to score) and K (models to train), and last the configuration file
-- (model_selection/config/trails.ini). The two _gpu procedures need the cache service and the refinement
-- service running (cache_service/cache_service.py, model_selection/refinement_service.py).


CREATE OR REPLACE
PROCEDURE model_selection_end2end(dataset TEXT, selected_columns TEXT[], budget TEXT, config_file TEXT)
LANGUAGE plpgsql
AS $$
DECLARE
    result_status TEXT;
BEGIN
    -- a demonstration on a small sample: the first 3,200 rows of the training table to score and train on,
    -- the first 3,200 rows of the validation table to validate on
    EXECUTE format('
                SELECT model_selection(
                    %L,
                    (SELECT json_agg(row_to_json(t))::text FROM (SELECT %s FROM %I LIMIT 3200) AS t),
                    (SELECT json_agg(row_to_json(v))::text FROM (SELECT %s FROM %I LIMIT 3200) AS v),
                    %L, %L
                )',
                dataset,
                array_to_string(selected_columns, ', '), dataset || '_train',
                array_to_string(selected_columns, ', '), dataset || '_valid',
                budget, config_file)
        INTO result_status;
    RAISE NOTICE 'model_selection result: %', result_status;
END; $$;


CREATE OR REPLACE
PROCEDURE model_selection_workloads(dataset TEXT, selected_columns TEXT[], N INTEGER, K INTEGER, config_file TEXT)
LANGUAGE plpgsql
AS $$
DECLARE
    result_status TEXT;
BEGIN
    -- the whole training table, in random order, to score and train on; the whole validation table to validate on
    EXECUTE format('
                SELECT model_selection_workloads(
                    %L,
                    (SELECT json_agg(row_to_json(t))::text FROM (SELECT %s FROM %I ORDER BY RANDOM()) AS t),
                    (SELECT json_agg(row_to_json(v))::text FROM (SELECT %s FROM %I) AS v),
                    %s, %s, %L
                )',
                dataset,
                array_to_string(selected_columns, ', '), dataset || '_train',
                array_to_string(selected_columns, ', '), dataset || '_valid',
                N, K, config_file)
        INTO result_status;
    RAISE NOTICE 'model_selection result: %', result_status;
END; $$;


CREATE OR REPLACE
PROCEDURE model_selection_end2end_gpu(dataset TEXT, selected_columns TEXT[], budget TEXT, config_file TEXT)
LANGUAGE plpgsql
AS $$
DECLARE
    result_status TEXT;
BEGIN
    EXECUTE format('
                WITH batch_rows AS (
                    SELECT %s
                    FROM %I
                    ORDER BY RANDOM()
                )
                SELECT model_selection_trails(
                    %L, json_agg(row_to_json(t))::text, %L, %L
                )
                FROM batch_rows AS t',
                array_to_string(selected_columns, ', '), dataset || '_train', dataset, budget, config_file)
        INTO result_status;
    RAISE NOTICE 'model_selection result: %', result_status;
END; $$;


CREATE OR REPLACE
PROCEDURE model_selection_workloads_gpu(dataset TEXT, selected_columns TEXT[], N INTEGER, K INTEGER, config_file TEXT)
LANGUAGE plpgsql
AS $$
DECLARE
    result_status TEXT;
BEGIN
    EXECUTE format('
                WITH batch_rows AS (
                    SELECT %s
                    FROM %I
                    ORDER BY RANDOM()
                )
                SELECT model_selection_trails_workloads(
                    %L, json_agg(row_to_json(t))::text, %s, %s, %L
                )
                FROM batch_rows AS t',
                array_to_string(selected_columns, ', '), dataset || '_train', dataset, N, K, config_file)
        INTO result_status;
    RAISE NOTICE 'model_selection result: %', result_status;
END; $$;


CREATE OR REPLACE
PROCEDURE model_selection_steps(dataset TEXT, selected_columns TEXT[], budget TEXT, batch_size INTEGER, config_file TEXT)
LANGUAGE plpgsql
AS $$
DECLARE
    result_status TEXT;
    -- one random mini-batch of the dataset; %%s stands for the call of the function that gets it
    one_batch TEXT := format('
                WITH batch_rows AS (
                    SELECT %s
                    FROM %I
                    ORDER BY RANDOM()
                    LIMIT %s
                )
                SELECT %%s
                FROM batch_rows AS t', array_to_string(selected_columns, ', '), dataset || '_train', batch_size);
    score_time TEXT;
    train_time TEXT;
    coordinator_k integer;
    coordinator_u integer;
    coordinator_n integer;
BEGIN
    -- 1. the time to score one model
    EXECUTE format(one_batch, format('profiling_filtering_phase(%L, json_agg(row_to_json(t))::text, %L)',
                                     dataset, config_file)) INTO result_status;
    score_time := json_extract_path_text(result_status::json, 'time');
    RAISE NOTICE '1. profiling_filtering_phase, score_time: %', score_time;

    -- 2. the time to train one model for one epoch
    EXECUTE format(one_batch, format('profiling_refinement_phase(%L, json_agg(row_to_json(t))::text, %L)',
                                     dataset, config_file)) INTO result_status;
    train_time := json_extract_path_text(result_status::json, 'time');
    RAISE NOTICE '2. profiling_refinement_phase, train_time: %', train_time;

    -- 3. the coordinator gives N, K and U
    EXECUTE format('SELECT coordinator(%L, %L, %L, %L, false, %L)', dataset, score_time, train_time, budget, config_file)
        INTO result_status;
    coordinator_k := (json_extract_path_text(result_status::json, 'k'))::integer;
    coordinator_u := (json_extract_path_text(result_status::json, 'u'))::integer;
    coordinator_n := (json_extract_path_text(result_status::json, 'n'))::integer;
    RAISE NOTICE '3. coordinator result: k = %, u = %, n = %', coordinator_k, coordinator_u, coordinator_n;

    -- 4. the filtering phase gives the K models with the highest scores
    EXECUTE format(one_batch, format('filtering_phase(%L, json_agg(row_to_json(t))::text, %s, %s, %L)',
                                     dataset, coordinator_n, coordinator_k, config_file)) INTO result_status;
    RAISE NOTICE '4. filtering phase, k models: %', result_status;
END; $$;
