from .mag_bert import Param as BaseParam
from .torch_utilsn import utils_param


class Param(BaseParam):
    """Run the full control and three ablations with fixed Base hyperparameters."""

    def _get_hyper_parameters(self, args):
        parameters = super()._get_hyper_parameters(args)
        parameters['ablation_mode'] = [
            'full',
            'label_cons_only',
            'label_classifier_only',
            'without_both',
        ]
        
        mode = args.ablation_mode
        parameters.update(utils_param.get(mode, {}))
        return parameters
