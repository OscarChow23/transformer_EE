"""
Load the data
"""

import numpy as np
import torch

from transformer_ee.dataloader.noise import normalized_noise


def get_sample_indices(sample_size: int, config) -> tuple:
    """
    USED BY PANDAS.
    A function to get the indices of the sample rows from a whole Pandas DataFrame.

    sample_size:    the number of samples
    config:         the configuration dictionary
    return:         the indices of train, validation and test sets
    """

    seed = config["seed"]

    _indices = np.arange(sample_size)
    np.random.seed(seed)
    np.random.shuffle(_indices)

    test_size = config["test_size"]
    valid_size = config["valid_size"]

    # test_size and valid_size can be either int or float
    if isinstance(test_size, float):
        test_size = int(sample_size * test_size)
    if isinstance(valid_size, float):
        valid_size = int(sample_size * valid_size)

    train_indicies = _indices[: sample_size - valid_size - test_size]
    valid_indicies = _indices[
        sample_size - valid_size - test_size : sample_size - test_size
    ]
    test_indicies = _indices[sample_size - test_size :]

    print("train indicies size:\t", len(train_indicies))
    print("valid indicies size:\t", len(valid_indicies))
    print("test  indicies size:\t", len(test_indicies))

    return train_indicies, valid_indicies, test_indicies


def get_sample_sizes(sample_size: int, config) -> tuple:
    """
    USED BY POLARS.
    A function to get the sizes of the samples.

    sample_size:    the number of samples
    config:         the configuration dictionary
    return:         a tuple of three integers:
                        the number of training samples,
                        the number of validation samples,
                        the number of test samples
    """

    test_size = config["test_size"]
    valid_size = config["valid_size"]

    # test_size and valid_size can be either int or float
    if isinstance(test_size, float):
        test_size = int(sample_size * test_size)
    if isinstance(valid_size, float):
        valid_size = int(sample_size * valid_size)

    print("train indicies size:\t", sample_size - test_size - valid_size)
    print("valid indicies size:\t", valid_size)
    print("test  indicies size:\t", test_size)

    return sample_size - test_size - valid_size, valid_size, test_size


def get_train_valid_test_dataloader(config: dict):  # pylint: disable=R0914
    """
    A function to get the train, validation and test datasets
    Use the statistic of the training set to normalize the validation and test sets
    """

    dataframe_type = config.get("dataframe_type", "pandas")
    if "target_cap" in config:
        from transformer_ee.dataloader.target_cap import validate_target_cap

        validate_target_cap(config)
    train_sampler = None  # set for "sampler" configs; otherwise the loader shuffles as before
    if config.get("split_column") and config.get("hash_split"):
        raise ValueError("split_column and hash_split are mutually exclusive; set split_column to null when using hash_split")
    if config.get("subsample") and not (config.get("split_column") or config.get("hash_split")):  # never ignore a requested subsample silently
        raise ValueError("subsample requires split_column or hash_split (polars)")
    if dataframe_type == "pandas":
        import pandas as pd  # pylint: disable=C0415

        from transformer_ee.dataloader.pd_dataset import (  # pylint: disable=C0415
            Normalized_pandas_Dataset_with_cache,
        )

        if config.get("split_column") or config.get("hash_split") or config.get("sampler"):
            raise ValueError("split_column, hash_split and sampler are only supported with dataframe_type 'polars'")
        df = pd.read_csv(config["data_path"])
        train_idx, valid_idx, test_idx = get_sample_indices(len(df), config)
        train_set = Normalized_pandas_Dataset_with_cache(
            config, df.iloc[train_idx].reset_index(drop=True, inplace=False)
        )
        valid_set = Normalized_pandas_Dataset_with_cache(
            config,
            df.iloc[valid_idx].reset_index(drop=True, inplace=False),
            weighter=train_set.weighter,
        )
        test_set = Normalized_pandas_Dataset_with_cache(
            config,
            df.iloc[test_idx].reset_index(drop=True, inplace=False),
            weighter=train_set.weighter,
        )
    elif dataframe_type == "polars":
        from transformer_ee.dataloader.pl_dataset import (  # pylint: disable=C0415
            Normalized_Polars_Dataset_with_cache,
            get_polars_df_from_file,
        )

        df = get_polars_df_from_file(config["data_path"])
        split_column = config.get("split_column")
        hash_split = config.get("hash_split")
        if split_column or hash_split:
            # Pre-assigned or deterministic hashed split (rows keep file order,
            # so result.csv lines up with the file's test rows).
            import polars as pl  # pylint: disable=C0415

            if hash_split:
                from transformer_ee.utils.event_hash import assign_hash_split  # pylint: disable=C0415

                split_arr = assign_hash_split(df, hash_split)
                split_series = pl.Series("_hash_split", split_arr)
                split_desc = f"hash_split {hash_split}"
            else:
                labels = set(df.get_column(split_column).unique().to_list())
                if not labels <= {"train", "valid", "test"}:
                    raise ValueError(f"{split_column} has labels {labels}; expected train/valid/test")
                split_series = df.get_column(split_column)
                split_desc = split_column
            sub = config.get("subsample")
            if sub:
                # Lets one input sample's size be reduced when several samples are trained together:
                # drops a hashed share of its train/valid rows; test rows are never touched.
                if "test" in sub["splits"]:
                    raise ValueError("subsample must not touch test rows")
                from transformer_ee.utils.event_hash import event_uniform  # pylint: disable=C0415

                ids = (df[c].cast(pl.UInt64).to_numpy() for c in ("run", "subrun", "cycle", "evt"))
                u = event_uniform(*ids, sub["seed"])  # same per-event hash as the split column
                drop = ((df["sample"].to_numpy() == sub["sample"])
                        & split_series.is_in(sub["splits"]).to_numpy() & (u >= sub["keep"]))
                keep_mask = pl.Series(~drop)
                df = df.filter(keep_mask)
                split_series = split_series.filter(keep_mask)
                print("subsample dropped:\t", int(drop.sum()), sub)
            train_df, valid_df, test_df = (
                df.filter(split_series == name) for name in ("train", "valid", "test")
            )
            del df, split_series
            print("split from:\t", split_desc)
            print("train indicies size:\t", train_df.height)
            print("valid indicies size:\t", valid_df.height)
            print("test  indicies size:\t", test_df.height)
        else:
            randomdf = df.sample(fraction=1.0, seed=config["seed"], shuffle=True)
            del df
            sizes = get_sample_sizes(randomdf.height, config)
            train_df = randomdf.slice(offset=0, length=sizes[0])
            valid_df = randomdf.slice(offset=sizes[0], length=sizes[1])
            test_df = randomdf.slice(offset=sizes[0] + sizes[1], length=sizes[2])
        train_set = Normalized_Polars_Dataset_with_cache(config, train_df)
        valid_set = Normalized_Polars_Dataset_with_cache(
            config,
            valid_df,
            weighter=train_set.weighter,
        )
        test_set = Normalized_Polars_Dataset_with_cache(
            config,
            test_df,
            weighter=train_set.weighter,
        )
        if "target_cap" in config:
            train_set.set_target_cap(config["target_cap"])
            valid_set.set_target_cap(config["target_cap"])
        if config.get("sampler"):
            # Before any item is read (the cache stores the weight). Valid and test keep the train-fitted weighter.
            import polars as pl  # pylint: disable=C0415

            from transformer_ee.utils import sampler as smp  # pylint: disable=C0415
            from transformer_ee.utils.weights import NullWeights, TableWeights  # pylint: disable=C0415

            if config["target"][0] != "trueE":
                raise ValueError("sampler rates are defined on trueE, which must be target[0]")
            ys = lambda ds: (ds.df["trueE"].cast(pl.Float64).to_numpy(), ds.df["sample"].to_numpy())
            table = smp.fit_rates(*ys(train_set), config["sampler"])
            valid_set.matched_weights = smp.matched_weights(table, *ys(valid_set))
            if "hybrid_beta" in config["sampler"]:
                beta = float(config["sampler"]["hybrid_beta"])
                draw_table, w_table = smp.hybrid_draw_and_weight_tables(table, smp.cell_counts(*ys(train_set)), beta)
                train_set.weighter = TableWeights(w_table)
                draw_rates = smp.rates_of(draw_table, *ys(train_set))
                print(f"sampler hybrid_beta={beta}: M={int(round(draw_rates.sum())):,} "
                      f"(max_draw={draw_rates.max():.2f}, max_w={w_table.max():.2f})")
            else:
                train_set.weighter = NullWeights()  # the sampler is the flattening
                draw_rates = smp.rates_of(table, *ys(train_set))
            train_sampler = smp.BalancedSampler(draw_rates, config["sampler"]["method"], config["seed"])
            if ("hybrid_beta" not in config["sampler"]
                    and "rate_power" not in config["sampler"]
                    and config["sampler"]["method"] == "B2n"):
                if train_sampler.total_draws != 2 * len(train_set):
                    raise ValueError(f"Plain B2n total_draws ({train_sampler.total_draws}) != 2N ({2 * len(train_set)})")

    else:
        raise ValueError(
            f"Unknown dataframe_type: {dataframe_type}. Supported types: ['pandas', 'polars']"
        )

    train_set.statistic()
    train_set.normalize()
    valid_set.normalize(train_set.stat)
    test_set.normalize(train_set.stat)

    batch_size_train = config["batch_size_train"]
    batch_size_valid = config["batch_size_valid"]
    batch_size_test = config["batch_size_test"]

    train_collate_fn = None
    if "noise" in config:
        train_collate_fn = normalized_noise(config, train_set.stat)

    trainloader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size_train,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=config.get("num_workers", 10),
        collate_fn=train_collate_fn,
    )

    validloader = torch.utils.data.DataLoader(
        valid_set,
        batch_size=batch_size_valid,
        shuffle=False,
        num_workers=config.get("num_workers", 10),
    )

    testloader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size_test,
        shuffle=False,
        num_workers=config.get("num_workers", 10),
    )

    return trainloader, validloader, testloader, train_set.stat
