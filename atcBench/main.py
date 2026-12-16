
import sys

import hydra
from omegaconf import DictConfig
from conf.CONFIG_CHOICE import CONFIG_NAME, CONFIG_PATH
from src.utils.utils import get_initialize_config, set_seed_from_config, getdata, get_optional_val, save_results, cleanMemory
from src.model.general import getClassifier
from src.utils.combo import rewrite_combo_data_override


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(exp_dict: DictConfig):

    config = get_initialize_config(exp_dict)
    model_config = config.model
    dataset = config.data.dataset
    set_seed_from_config(config)

    for fold in range(config.data.nfolds):
    #for fold in [0]:

        X_train, y_train, X_test, y_test = getdata(config, fold)
        X_val, y_val = get_optional_val(config, fold)

        clf = getClassifier(model_config, dataset)

        #Training
        if X_val is not None:
            clf.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            clf.fit(X_train, y_train)

        #Predicting
        y_pred_proba = clf.predict_proba(X_test)
        #y_pred = np.argmax(y_pred_proba, axis=-1)

        time_train = clf._time_to_train
        time_predict = clf._time_to_predict
        save_results(config, y_test, y_pred_proba, time_train, time_predict, fold,
                     n_epochs=getattr(clf, 'epoch_id', None), best_epoch=getattr(clf, 'best_epoch', None),
                     early_stop_metric=getattr(clf, 'early_stop_metric', None),
                     training_regime=getattr(clf, 'training_regime', None))

        #Cleaning memory
        cleanMemory(clf)

    print("Done.")



if __name__ == "__main__":
    sys.argv = rewrite_combo_data_override(sys.argv)
    main()